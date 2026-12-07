/**
 * @file input_interface.hpp
 * @brief Abstract base class for all input sources that can drive the G1 robot.
 *
 * InputInterface defines the polymorphic contract that every concrete input
 * handler (keyboard, gamepad, ZMQ, ROS2, …) must implement.  Two pure-virtual
 * methods form the core of the interface:
 *
 *   1. update()       – Poll the hardware / network for new data and latch it
 *                        into internal flags (called once per control-loop tick).
 *   2. handle_input() – Translate the latched flags into system-state changes
 *                        (motion switching, planner commands, heading adjustments,
 *                         operator start / stop, etc.).
 *
 * The base class also provides:
 *   - Upper-body joint targets, hand joint targets, and external token state.
 *   - Shared stdin buffering so the InterfaceManager can pre-read keys and
 *     dispatch them to the correct active interface.
 *   - A safety-reset mechanism used by managers when switching active
 *     interfaces to prevent stale commands from carrying over.
 *   - Keyboard-controlled hand-close-ratio helpers that are
 *     shared across all input modes (x/c keys).
 *
 * @note The class is non-copyable and non-movable by design.  Instances are
 *       always managed via std::unique_ptr by the owning manager.
 */

#ifndef INPUT_INTERFACE_HPP
#define INPUT_INTERFACE_HPP

#include <unistd.h>
#include <atomic>
#include <queue>
#include <memory>
#include <optional>
#include "utils.hpp"              // For DataBuffer  
#include "robot/robot_parameters.hpp"   // For HeadingState, OperatorState
#include "io/motion_data_reader.hpp" // For MotionDataReader, MotionSequence
#include "math_utils.hpp"         // For float_to_double
#include "policy/localmotion_kplanner.hpp" // For PlannerState, MovementState

/**
 * @class InputInterface
 * @brief Abstract base class for all input sources (keyboard, gamepad, ZMQ, ROS2).
 *
 * Concrete sub-classes must implement update() and handle_input().
 * The base class owns shared state (hand buffers, stdin queue)
 * that all implementations can use.
 */
class InputInterface {
public:

    /// Identifies the physical / logical source of this input interface.
    enum class InputType {
      KEYBOARD,   ///< Terminal stdin keyboard
      GAMEPAD,    ///< Unitree wireless gamepad (raw joystick data)
      ROS2,       ///< ROS 2 topics (msgpack-serialised ControlGoalMsg)
      NETWORK,    ///< ZMQ packed-message protocol (pose / planner topics)
      UNKNOWN     ///< Default / uninitialised
    };

    /// Virtual destructor ensures correct cleanup of derived classes.
    virtual ~InputInterface() = default;

    // ------------------------------------------------------------------
    // Pure-virtual interface
    // ------------------------------------------------------------------

    /**
     * @brief Poll the input source for new data and latch it internally.
     *
     * Called once per control-loop tick **before** handle_input().
     * Implementations should:
     *  - Read all available bytes / messages from their source.
     *  - Update per-frame boolean flags (e.g. start_control, delta_left).
     *  - NOT modify shared system state – that is done in handle_input().
     */
    virtual void update() = 0;

    /**
     * @brief Apply latched input flags to the system state.
     *
     * Called once per control-loop tick **after** update().
     *
     * @param motion_reader         Reference to the pre-loaded motion library.
     * @param current_motion        Currently-active MotionSequence (may be swapped).
     * @param current_frame         Playback cursor within current_motion.
     * @param operator_state        High-level operator signals (start/stop/play).
     * @param reinitialize_heading  Set to true to recapture the IMU heading.
     * @param heading_state_buffer  Thread-safe heading buffer (delta heading, init quat).
     * @param has_planner           Whether a locomotion planner is loaded.
     * @param planner_state         Planner enable / initialise state.
     * @param movement_state_buffer Thread-safe buffer for locomotion commands.
     * @param current_motion_mutex  Guards concurrent access to current_motion/frame.
     */
    virtual void handle_input(MotionDataReader& motion_reader,
                            std::shared_ptr<const MotionSequence>& current_motion,
                            int& current_frame,
                            OperatorState& operator_state,
                            bool& reinitialize_heading,
                            DataBuffer<HeadingState>& heading_state_buffer,
                            bool has_planner,
                            PlannerState& planner_state,
                            DataBuffer<MovementState>& movement_state_buffer,
                            std::mutex& current_motion_mutex,
                            bool& report_temperature) = 0;

    // ------------------------------------------------------------------
    // Capability queries – overridden by sub-classes as needed
    // ------------------------------------------------------------------

    /// @return The InputType tag for this concrete implementation.
    virtual InputType GetType() {
      return type_;
    }

    /// @return True if this interface provides upper-body joint targets (17 DOF).
    virtual bool HasUpperBodyControl() const {
      return has_upper_body_control_;
    }
    
    /// @return True if this interface provides Dex3 hand joint targets (7 DOF per hand).
    virtual bool HasHandJoints() const {
      return has_hand_joints_;
    }
    
    /// @return True if an external token-state vector is available (e.g. from ROS2/ZMQ).
    virtual bool HasExternalTokenState() const {
      return has_external_token_state_;
    }

    /**
     * @brief Retrieve the latest external token-state vector (if any).
     * @return A pair: {true, vector} if data is available; {false, {}} otherwise.
     */
    virtual std::pair<bool, std::vector<double>> GetExternalTokenState() const {
      if (!has_external_token_state_) {
        return {false, {}};
      }
      auto buffered_data = external_token_state_.GetDataWithTime();
      if (buffered_data.data) {
        return {true, *buffered_data.data};
      }
      return {false, {}};
    }
    
    // =========================================================================
    // Hand max close ratio control (keyboard-controlled via X/C keys)
    // Controls how much the Dex3 hands can close (0.2 = 80% open, 1.0 = fully closed)
    // =========================================================================
    
    // Get the current max close ratio (keyboard-controlled)
    virtual double GetMaxCloseRatio() const {
        return max_close_ratio_;
    }
    
    // Set initial max close ratio (from command line or initialization)
    virtual void SetMaxCloseRatio(double ratio) {
        max_close_ratio_.store(std::clamp(ratio, 0.2, 1.0), std::memory_order_relaxed);
    }
    
    // Adjust max close ratio by delta (X = +0.1, C = -0.1), clipped to [0.2, 1.0]
    virtual void AdjustMaxCloseRatio(double delta) {
        double new_val = std::clamp(max_close_ratio_.load(std::memory_order_relaxed) + delta, 0.2, 1.0);
        max_close_ratio_.store(new_val, std::memory_order_relaxed);
        std::cout << "[InputInterface] Max close ratio adjusted to: " << new_val 
                  << " (range: 0.2-1.0, higher = more closed)" << std::endl;
    }

    // ------------------------------------------------------------------
    // Layout: [left_wrist, right_wrist, head, tracker1, tracker2] × xyz
    // ------------------------------------------------------------------

    /**
     * @return {true, positions} if 5-point tracking is active; {false, defaults} otherwise.
     */

    // ------------------------------------------------------------------
    // Hand / upper-body joint accessors
    // ------------------------------------------------------------------

    /**
     * @brief Get 7-DOF Dex3 hand joint positions.
     * @param is_left  true → left hand, false → right hand.
     * @return {true, joints} if hand joint data is available; {false, defaults} otherwise.
     *         Default left  = {0, 0,  1.75, -1.57, -1.75, -1.57, -1.75}
     *         Default right = {0, 0, -1.75,  1.57,  1.75,  1.57,  1.75}
     */
    virtual std::pair<bool, std::array<double, 7>> GetHandPose(bool is_left) const {
        if(!has_hand_joints_) {
            if(is_left) {
                return {false, {0, 0, 1.75, -1.57, -1.75, -1.57, -1.75 }};
            } else {
                return {false, {0, 0, -1.75,  1.57,  1.75,  1.57,  1.75 }};
            }
        }
        if(is_left) {
            auto buffered_data = left_hand_joint_.GetDataWithTime();
            if (buffered_data.data) {
                return {true, *buffered_data.data};
            }
            else {
                return {false, {0, 0, 1.75, -1.57, -1.75, -1.57, -1.75 }};
            }
        } else {
            auto buffered_data = right_hand_joint_.GetDataWithTime();
            if (buffered_data.data) {
                return {true, *buffered_data.data};
            } else {
                return {false, {0, 0, -1.75,  1.57,  1.75,  1.57,  1.75 }};
            }
        }
    }

    /// @brief Get upper-body joint target positions (17 DOF, radians).
    /// @return {true, positions} if upper-body data is available; {false, zeros} otherwise.
    virtual std::pair<bool, std::array<double, 17>> GetUpperBodyJointPositions() const {
        if(!has_upper_body_control_) {
            return {false, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
        }
        auto buffered_data = upper_body_joint_positions_.GetDataWithTime();
        if (buffered_data.data) {
            return {true, *buffered_data.data};
        }
        return {false, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    }

    /// @brief Get the last update time of the input interface.
    virtual std::optional<std::chrono::steady_clock::time_point> GetLastUpdateTime() const {
        // Return empty optional as a default, implementers should override this if they have a timestamp
        return {};
    }

    // ------------------------------------------------------------------
    // Shared stdin buffering
    // ------------------------------------------------------------------
    /**
     * @brief Read one character, trying the manager-pushed buffer first, then raw stdin.
     *
     * When an InterfaceManager is active, it pre-reads stdin and dispatches
     * keys: manager-level shortcuts are consumed, everything else is queued
     * via PushStdinChar() for the active interface to read later.
     *
     * @param[out] ch  The character that was read.
     * @return True if a character was available, false otherwise.
     */
    bool ReadStdinChar(char& ch) {
        // First check if we have buffered keys from manager
        if (!stdin_buffer_.empty()) {
            ch = stdin_buffer_.front();
            stdin_buffer_.pop();
            return true;
        }
        // Otherwise read directly from stdin (non-blocking)
        return read(STDIN_FILENO, &ch, 1) > 0;
    }

    /// Queue a key into this interface's stdin buffer (used by managers).
    void PushStdinChar(char ch) {
        stdin_buffer_.push(ch);
    }

    // ------------------------------------------------------------------
    // Safety-reset mechanism  (used when switching active interfaces)
    // ------------------------------------------------------------------

    /// Flag that tells the interface to abandon its current mode and return
    /// to a safe default (disable planner, stop streaming, etc.).
    std::atomic<bool> reset_to_safe_state_{false};

    /// Called by the manager to request a safety reset on this interface.
    void TriggerSafetyReset() {
        reset_to_safe_state_.store(true, std::memory_order_release);
    }

    /// Atomically check and clear the safety-reset flag.
    /// @return True if a reset was requested since the last call.
    bool CheckAndClearSafetyReset() {
        return reset_to_safe_state_.exchange(false, std::memory_order_acq_rel);
    }

protected:
    /// Protected default constructor – only concrete sub-classes may instantiate.
    InputInterface() = default;

    // Non-copyable, non-movable (instances are managed via unique_ptr).
    InputInterface(const InputInterface&) = delete;
    InputInterface& operator=(const InputInterface&) = delete;
    InputInterface(InputInterface&&) = delete;
    InputInterface& operator=(InputInterface&&) = delete;

    // ------------------------------------------------------------------
    // Capability flags – set by sub-class constructors / update methods
    // ------------------------------------------------------------------
    InputType type_ = InputType::UNKNOWN;             ///< Concrete input source tag.
    std::atomic<bool> has_hand_joints_{false};        ///< Dex3 hand joint data available.
    std::atomic<bool> has_external_token_state_{false}; ///< External token-state vector available.
    std::atomic<bool> has_upper_body_control_{false}; ///< Upper-body 17-DOF targets available.

    // ------------------------------------------------------------------
    // Thread-safe data buffers (written by input threads, read by control loop)
    // ------------------------------------------------------------------

    /// Upper-body target joint positions (17 DOF, radians).
    DataBuffer<std::array<double, 17>> upper_body_joint_positions_;
    
    /// Left-hand Dex3 joint positions (7 DOF).
    DataBuffer<std::array<double, 7>> left_hand_joint_;
    /// Right-hand Dex3 joint positions (7 DOF).
    DataBuffer<std::array<double, 7>> right_hand_joint_;
    
    /// Arbitrary external token-state vector (e.g. latent codes from a remote model).
    DataBuffer<std::vector<double>> external_token_state_;

    /// Keyboard-controlled max close ratio for Dex3 hands.
    /// Adjusted via keyboard (X = +0.1, C = −0.1), clamped to [0.2, 1.0].
    /// 1.0 = fully closed allowed (default); use --max-close-ratio CLI arg to limit.
    std::atomic<double> max_close_ratio_{1.0};

    /// Shared stdin buffer – the InterfaceManager pushes non-manager keys here
    /// for the currently-active interface to consume via ReadStdinChar().
    std::queue<char> stdin_buffer_;
};

#endif // INPUT_INTERFACE_HPP
