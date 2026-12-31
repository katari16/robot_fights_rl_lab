/**
 * @file control_policy.hpp
 * @brief TensorRT-accelerated control-policy engine (observations → actions).
 *
 * PolicyEngine loads an ONNX policy model, converts it to TensorRT at first
 * run (cached on disk), and provides GPU-accelerated inference with optional
 * CUDA graph capture for deterministic, sub-millisecond latency.
 *
 * ## I/O Contract
 *
 *   - **Input**: required tensor `obs_dict` (float32, dimension = policy obs size).
 *   - **Optional KV-cache inputs**: `past_key_values`, `cache_valid`, `abs_position`.
 *   - **Output**: required tensor `action` (float32, dimension = G1_NUM_MOTOR = 29).
 *   - **Optional KV-cache outputs**: `present_key_values`, `present_cache_valid`,
 *     `present_abs_position`.
 *
 * ## Typical Usage
 *
 *   1. `Initialize(model_path)` – convert + load the TRT engine.
 *   2. Fill `GetInputBuffer()` with observation data.
 *   3. `Infer()` – runs GPU inference and populates `GetActionBuffer()`.
 *   4. (Optional) `CaptureGraph()` after the first successful `Infer()` to
 *      lock the CUDA graph for all subsequent calls.
 */

#ifndef POLICY_ENGINE_HPP
#define POLICY_ENGINE_HPP

#include <memory>
#include <string>
#include <array>
#include <vector>
#include <map>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <cuda_runtime.h>
#include <onnxruntime_cxx_api.h>
#include <inference/InferenceEngine.h>
#include "robot/robot_parameters.hpp"

/**
 * @class PolicyEngine
 * @brief Runs the main RL control policy on GPU via TensorRT.
 *
 * Owns CUDA resources (stream, graph, graph-exec) and pinned-memory I/O
 * buffers.  Non-copyable; destroyed via `Destroy()` or the destructor.
 */
class PolicyEngine {
public:

  PolicyEngine() = default;
  ~PolicyEngine() { Destroy(); }

  /**
   * @brief Initialize the control policy from a model path
   * @param model_path Path to ONNX model file (will be converted to TensorRT)
   * @param use_fp16 Whether to use FP16 precision
   * @return true if initialization successful, false otherwise
   */
  bool Initialize(const std::string& model_path, bool use_fp16 = false) {
    if (model_path.empty()) {
      std::cerr << "✗ PolicyEngine::Initialize - Empty model path" << std::endl;
      return false;
    }

    config_.model_path = model_path;
    config_.use_fp16 = use_fp16;
    rope_max_seq_len_ = 0;

    try {
      std::cout << "Loading policy model..." << std::endl;

      inference_engine_ = std::make_unique<TRTInferenceEngine>();

      // Setup options for ONNX to TensorRT conversion
      Options options;
      options.deviceID = config_.device_id;
      std::string prefix("policy_");
      if (use_fp16) { 
        options.precision = Precision::FP16; 
        prefix += "fp16_"; 
      }

      std::string cached_trt_file;
      if (!ConvertONNXToTRT(options, model_path, cached_trt_file, prefix, false)) {
        std::cerr << "✗ Failed to convert policy ONNX to TRT: " << model_path << std::endl;
        inference_engine_.reset();
        return false;
      }

      if (!inference_engine_->Initialize(cached_trt_file, options.deviceID, options.dynamic_axes_names)) {
        std::cerr << "✗ Failed to initialize policy TensorRT model: " << cached_trt_file << std::endl;
        inference_engine_.reset();
        return false;
      }

      if (!inference_engine_->InitInputs({})) {
        std::cerr << "✗ Failed to initialize policy TensorRT model inputs" << std::endl;
        inference_engine_.reset();
        return false;
      }

      std::cout << "✓ Successfully converted ONNX to TRT: " << cached_trt_file << std::endl;

      // Validate required inputs
      auto input_names = inference_engine_->GetInputTensorNames();
      if (std::find(input_names.begin(), input_names.end(), std::string("obs_dict")) == input_names.end()) {
        std::cerr << "✗ Policy input tensor 'obs_dict' not found. Available inputs: ";
        for (const auto& n : input_names) std::cerr << n << ' ';
        std::cerr << std::endl;
        inference_engine_.reset();
        return false;
      }
      input_tensor_name_ = "obs_dict";
      if (inference_engine_->GetTensorDataType(input_tensor_name_) != DataType::FLOAT) {
        std::cerr << "✗ Policy input 'obs_dict' must be float32" << std::endl;
        inference_engine_.reset();
        return false;
      }

      // Initialize input buffer
      std::vector<int64_t> input_dims;
      inference_engine_->GetTensorShape(input_tensor_name_, input_dims);
      
      config_.input_dimension = std::accumulate(
        input_dims.begin(), input_dims.end(), static_cast<size_t>(1), std::multiplies<size_t>()
      );
      policy_input_buffer_.resize(config_.input_dimension, 0.0f);

      // Set initial input data (zeros)
      inference_engine_->SetInputData(input_tensor_name_, policy_input_buffer_);

      kv_cache_enabled_ =
        std::find(input_names.begin(), input_names.end(), std::string("past_key_values")) != input_names.end() &&
        std::find(input_names.begin(), input_names.end(), std::string("cache_valid")) != input_names.end() &&
        std::find(input_names.begin(), input_names.end(), std::string("abs_position")) != input_names.end();
      if (kv_cache_enabled_) {
        past_key_values_tensor_name_ = "past_key_values";
        cache_valid_tensor_name_ = "cache_valid";
        abs_position_tensor_name_ = "abs_position";
        if (inference_engine_->GetTensorDataType(past_key_values_tensor_name_) != DataType::FLOAT ||
            inference_engine_->GetTensorDataType(cache_valid_tensor_name_) != DataType::FLOAT ||
            inference_engine_->GetTensorDataType(abs_position_tensor_name_) != DataType::FLOAT) {
          std::cerr << "✗ KV-cache policy inputs must be float32" << std::endl;
          inference_engine_.reset();
          return false;
        }
        past_key_values_buffer_.resize(GetTensorElementCount(past_key_values_tensor_name_), 0.0f);
        present_key_values_buffer_.resize(past_key_values_buffer_.size(), 0.0f);
        cache_valid_buffer_.resize(GetTensorElementCount(cache_valid_tensor_name_), 0.0f);
        present_cache_valid_buffer_.resize(cache_valid_buffer_.size(), 0.0f);
        abs_position_buffer_.resize(GetTensorElementCount(abs_position_tensor_name_), 0.0f);
        present_abs_position_buffer_.resize(abs_position_buffer_.size(), 0.0f);
        inference_engine_->SetInputData(past_key_values_tensor_name_, past_key_values_buffer_);
        inference_engine_->SetInputData(cache_valid_tensor_name_, cache_valid_buffer_);
        inference_engine_->SetInputData(abs_position_tensor_name_, abs_position_buffer_);
        rope_max_seq_len_ = LoadOnnxMetadataUint64(model_path, "rope_max_seq_len");
      }

      // Validate required outputs
      auto output_names = inference_engine_->GetOutputTensorNames();
      if (output_names.empty()) {
        std::cerr << "✗ Policy model has no outputs" << std::endl;
        inference_engine_.reset();
        return false;
      }
      if (std::find(output_names.begin(), output_names.end(), std::string("action")) == output_names.end()) {
        std::cerr << "✗ Policy output tensor 'action' not found. Available outputs: ";
        for (const auto& n : output_names) std::cerr << n << ' ';
        std::cerr << std::endl;
        inference_engine_.reset();
        return false;
      }
      output_tensor_name_ = "action";
      if (kv_cache_enabled_) {
        if (std::find(output_names.begin(), output_names.end(), std::string("present_key_values")) == output_names.end() ||
            std::find(output_names.begin(), output_names.end(), std::string("present_cache_valid")) == output_names.end() ||
            std::find(output_names.begin(), output_names.end(), std::string("present_abs_position")) == output_names.end()) {
          std::cerr << "✗ KV-cache policy is missing one or more present_* outputs" << std::endl;
          inference_engine_.reset();
          return false;
        }
        present_key_values_tensor_name_ = "present_key_values";
        present_cache_valid_tensor_name_ = "present_cache_valid";
        present_abs_position_tensor_name_ = "present_abs_position";
      }

      // Get output dimensions
      std::vector<int64_t> output_dims;
      if (inference_engine_->GetTensorShape(output_tensor_name_, output_dims)) {
        config_.action_dimension = std::accumulate(
          output_dims.begin(), output_dims.end(), 1, std::multiplies<size_t>()
        );
      }

      // Validate action dimension matches robot configuration
      if (config_.action_dimension != G1_NUM_MOTOR) {
        std::cerr << "✗ Policy action dimension (" << config_.action_dimension 
                  << ") doesn't match G1 robot motors (" << G1_NUM_MOTOR << ")" << std::endl;
        inference_engine_.reset();
        return false;
      }

      action_buffer_.resize(config_.action_dimension, 0.0f);

      // Create CUDA stream
      cudaError_t cuda_status = cudaStreamCreate(&cuda_stream_);
      if (cuda_status != cudaSuccess) {
        std::cerr << "✗ Failed to create CUDA stream: " << cudaGetErrorString(cuda_status) << std::endl;
        inference_engine_.reset();
        return false;
      }

      initialized_ = true;
      std::cout << "✓ Policy engine initialized successfully!" << std::endl;
      std::cout << "  Model: " << model_path << std::endl;
      std::cout << "  Input dimension: " << config_.input_dimension << std::endl;
      std::cout << "  Action dimension: " << config_.action_dimension << std::endl;
      std::cout << "  Input tensor: " << input_tensor_name_ << std::endl;
      std::cout << "  Output tensor: " << output_tensor_name_ << std::endl;
      std::cout << "  KV cache: " << (kv_cache_enabled_ ? "enabled" : "disabled") << std::endl;
      if (kv_cache_enabled_) {
        std::cout << "  RoPE max seq len: "
                  << (rope_max_seq_len_ > 0 ? std::to_string(rope_max_seq_len_) : "unset")
                  << std::endl;
      }
      std::cout << "  Precision: " << (use_fp16 ? "FP16" : "FP32") << std::endl;
      return true;

    } catch (const std::exception& e) {
      std::cerr << "✗ PolicyEngine::Initialize - Exception: " << e.what() << std::endl;
      inference_engine_.reset();
      return false;
    } catch (...) {
      std::cerr << "✗ PolicyEngine::Initialize - Unknown TensorRT/CUDA exception. "
                   "Check CUDA driver and TensorRT compatibility." << std::endl;
      inference_engine_.reset();
      return false;
    }
  }

  /**
   * @brief Set input data for the control policy
   * @param data Input data buffer
   * @param element_count Number of elements
   */
  template<typename T>
  void SetInputData(const T* data, size_t element_count) {
    if (!initialized_ || !inference_engine_) { return; }
    inference_engine_->SetInputData(input_tensor_name_, data, element_count);
  }

  /**
   * @brief Set input data asynchronously
   * @param data Input data buffer
   * @param element_count Number of elements
   * @param stream CUDA stream for async operation
   */
  template<typename T>
  void SetInputDataAsync(const T* data, size_t element_count, cudaStream_t stream) {
    if (!initialized_ || !inference_engine_) { return; }
    inference_engine_->SetInputDataAsync(input_tensor_name_, data, element_count, stream);
  }

  /**
   * @brief Set input data using TPinnedVector
   * @param data Input data in TPinnedVector
   */
  template<typename T>
  void SetInputData(const TPinnedVector<T>& data) {
    if (!initialized_ || !inference_engine_) { return; }
    inference_engine_->SetInputData(input_tensor_name_, data);
  }

  /**
   * @brief Run control policy inference and populate internal action buffer
   * @param stream CUDA stream for inference (uses internal stream if nullptr)
   * @return true if inference successful, false otherwise
   */
  bool Infer(cudaStream_t stream = nullptr) {
    if (!initialized_) { 
      std::cerr << "✗ PolicyEngine::Infer - Not initialized" << std::endl; 
      return false; 
    }
    if (!inference_engine_) { 
      std::cerr << "✗ PolicyEngine::Infer - TensorRT engine not initialized" << std::endl; 
      return false; 
    }

    cudaStream_t infer_stream = (stream != nullptr) ? stream : cuda_stream_;
    MaybeResetRopeWindow();

    // Transfer input data from CPU to GPU
    inference_engine_->SetInputData(input_tensor_name_, policy_input_buffer_);
    if (kv_cache_enabled_) {
      inference_engine_->SetInputData(past_key_values_tensor_name_, past_key_values_buffer_);
      inference_engine_->SetInputData(cache_valid_tensor_name_, cache_valid_buffer_);
      inference_engine_->SetInputData(abs_position_tensor_name_, abs_position_buffer_);
    }

    if (graph_captured_ && cuda_graph_exec_ != nullptr) {
      cudaError_t status = cudaGraphLaunch(cuda_graph_exec_, infer_stream);
      if (status != cudaSuccess) {
        std::cerr << "✗ PolicyEngine::Infer - Failed to launch CUDA graph: " << cudaGetErrorString(status) << std::endl;
        return false;
      }
    } else {
      if (!inference_engine_->Enqueue(infer_stream)) {
        std::cerr << "✗ PolicyEngine::Infer - Failed to enqueue inference" << std::endl;
        return false;
      }
    }
    
    // Automatically populate internal action buffer after inference (GPU to CPU)
    inference_engine_->GetOutputDataAsync(output_tensor_name_, action_buffer_, infer_stream);
    if (kv_cache_enabled_) {
      inference_engine_->GetOutputDataAsync(
        present_key_values_tensor_name_, present_key_values_buffer_, infer_stream);
      inference_engine_->GetOutputDataAsync(
        present_cache_valid_tensor_name_, present_cache_valid_buffer_, infer_stream);
      inference_engine_->GetOutputDataAsync(
        present_abs_position_tensor_name_, present_abs_position_buffer_, infer_stream);
    }
    cudaStreamSynchronize(infer_stream);
    if (kv_cache_enabled_) {
      past_key_values_buffer_.swap(present_key_values_buffer_);
      cache_valid_buffer_.swap(present_cache_valid_buffer_);
      abs_position_buffer_.swap(present_abs_position_buffer_);
    }
    return true;
  }

  /**
   * @brief Capture CUDA graph for optimized execution
   * @return true if capture successful, false otherwise
   */
  bool CaptureGraph() {
    if (!initialized_ || !inference_engine_) {
      std::cerr << "✗ PolicyEngine::CaptureGraph - Cannot capture (engine not initialized)" << std::endl;
      return false;
    }
    if (graph_captured_) { 
      std::cout << "Control policy CUDA graph already captured" << std::endl;
      return true; 
    }

    std::cout << "Capturing control policy CUDA graph..." << std::endl;
    cudaStreamBeginCapture(cuda_stream_, cudaStreamCaptureModeRelaxed);
    if (!inference_engine_->Enqueue(cuda_stream_)) {
      std::cerr << "✗ Failed to enqueue control policy inference for CUDA graph capture" << std::endl;
      cudaStreamEndCapture(cuda_stream_, &cuda_graph_);
      return false;
    }
    cudaStreamEndCapture(cuda_stream_, &cuda_graph_);
    cudaStreamSynchronize(cuda_stream_);
    
    cudaGraphInstantiate(&cuda_graph_exec_, cuda_graph_, NULL, NULL, 0);
    
    graph_captured_ = true;
    std::cout << "✓ Control policy CUDA graph captured successfully!" << std::endl;
    return true;
  }

  /**
   * @brief Get CUDA stream used by control policy
   * @return CUDA stream handle
   */
  cudaStream_t GetCudaStream() const { return cuda_stream_; }

  /**
   * @brief Get CUDA graph (if captured)
   * @return CUDA graph handle
   */
  cudaGraph_t GetCudaGraph() const { return cuda_graph_; }

  /**
   * @brief Get CUDA graph execution instance
   * @return CUDA graph execution handle
   */
  cudaGraphExec_t GetCudaGraphExec() const { return cuda_graph_exec_; }

  /**
   * @brief Get input dimension
   * @return Input dimension size
   */
  size_t GetInputDimension() const { return config_.input_dimension; }

  /**
   * @brief Get action dimension
   * @return Action dimension size
   */
  size_t GetActionDimension() const { return config_.action_dimension; }

  bool UsesKvCache() const { return kv_cache_enabled_; }

  void ResetTemporalState() {
    std::fill(past_key_values_buffer_.begin(), past_key_values_buffer_.end(), 0.0f);
    std::fill(present_key_values_buffer_.begin(), present_key_values_buffer_.end(), 0.0f);
    std::fill(cache_valid_buffer_.begin(), cache_valid_buffer_.end(), 0.0f);
    std::fill(present_cache_valid_buffer_.begin(), present_cache_valid_buffer_.end(), 0.0f);
    std::fill(abs_position_buffer_.begin(), abs_position_buffer_.end(), 0.0f);
    std::fill(present_abs_position_buffer_.begin(), present_abs_position_buffer_.end(), 0.0f);
  }

  /**
   * @brief Check if control policy is initialized
   * @return true if initialized, false otherwise
   */
  bool IsInitialized() const { return initialized_; }

  /**
   * @brief Get input tensor names
   * @return Vector of input tensor names
   */
  std::vector<std::string> GetInputTensorNames() const {
    if (!initialized_ || !inference_engine_) { return {}; }
    return inference_engine_->GetInputTensorNames();
  }

  /**
   * @brief Get output tensor names
   * @return Vector of output tensor names
   */
  std::vector<std::string> GetOutputTensorNames() const {
    if (!initialized_ || !inference_engine_) { return {}; }
    return inference_engine_->GetOutputTensorNames();
  }

  /**
   * @brief Get reference to internal input buffer
   * @return Reference to input buffer
   */
  TPinnedVector<float>& GetInputBuffer() { return policy_input_buffer_; }

  /**
   * @brief Get reference to internal action buffer
   * @return Reference to action buffer
   */
  TPinnedVector<float>& GetActionBuffer() { return action_buffer_; }

  /**
   * @brief Get input tensor name
   * @return Input tensor name
   */
  const std::string& GetInputTensorName() const { return input_tensor_name_; }

  /**
   * @brief Get output tensor name
   * @return Output tensor name
   */
  const std::string& GetOutputTensorName() const { return output_tensor_name_; }

  /**
   * @brief Destroy and clean up control policy resources
   */
  void Destroy() {
    if (!initialized_) { return; }
    if (cuda_graph_exec_ != nullptr) { 
      cudaGraphExecDestroy(cuda_graph_exec_); 
      cuda_graph_exec_ = nullptr; 
    }
    if (cuda_graph_ != nullptr) { 
      cudaGraphDestroy(cuda_graph_); 
      cuda_graph_ = nullptr; 
    }
    if (cuda_stream_ != nullptr) { 
      cudaStreamDestroy(cuda_stream_); 
      cuda_stream_ = nullptr; 
    }
    if (inference_engine_) { 
      inference_engine_->Destroy(); 
      inference_engine_.reset(); 
    }
    graph_captured_ = false; 
    initialized_ = false;
  }

private:
  size_t GetTensorElementCount(const std::string& tensor_name) const {
    std::vector<int64_t> dims;
    if (!inference_engine_->GetTensorShape(tensor_name, dims)) {
      return 0;
    }
    return std::accumulate(
      dims.begin(), dims.end(), static_cast<size_t>(1), std::multiplies<size_t>()
    );
  }

  size_t LoadOnnxMetadataUint64(
      const std::string& model_path, const std::string& key) const {
    try {
      Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "policy_metadata");
      Ort::SessionOptions session_options;
      session_options.SetIntraOpNumThreads(1);
      Ort::Session session(env, model_path.c_str(), session_options);
      Ort::AllocatorWithDefaultOptions allocator;
      Ort::ModelMetadata metadata = session.GetModelMetadata();
      Ort::AllocatedStringPtr value =
        metadata.LookupCustomMetadataMapAllocated(key.c_str(), allocator);
      if (value == nullptr || value.get() == nullptr) {
        return 0;
      }
      return static_cast<size_t>(std::stoull(value.get()));
    } catch (const std::exception& e) {
      std::cout << "Warning: could not read ONNX metadata '" << key
                << "': " << e.what() << std::endl;
      return 0;
    }
  }

  void MaybeResetRopeWindow() {
    if (!kv_cache_enabled_ || rope_max_seq_len_ == 0 || abs_position_buffer_.empty()) {
      return;
    }
    const size_t reset_at = rope_max_seq_len_ > rope_reset_margin_
      ? rope_max_seq_len_ - rope_reset_margin_
      : rope_max_seq_len_;
    const bool should_reset = std::any_of(
      abs_position_buffer_.begin(),
      abs_position_buffer_.end(),
      [reset_at](float position) {
        return position >= static_cast<float>(reset_at);
      });
    if (!should_reset) {
      return;
    }
    std::cout << "Warning: RoPE position reached exported limit window; "
              << "resetting policy KV cache and abs_position." << std::endl;
    ResetTemporalState();
  }

  // Internal configuration state
  struct Config {
    std::string model_path;
    int device_id = 0;
    size_t input_dimension = 0;
    size_t action_dimension = 0;
    bool use_fp16 = false;
  };
  Config config_;

  // TensorRT inference engine
  std::unique_ptr<TRTInferenceEngine> inference_engine_;

  // Tensor names
  std::string input_tensor_name_;
  std::string output_tensor_name_;
  std::string past_key_values_tensor_name_;
  std::string cache_valid_tensor_name_;
  std::string abs_position_tensor_name_;
  std::string present_key_values_tensor_name_;
  std::string present_cache_valid_tensor_name_;
  std::string present_abs_position_tensor_name_;

  // CUDA resources
  cudaStream_t cuda_stream_ = nullptr;
  cudaGraph_t cuda_graph_ = nullptr;
  cudaGraphExec_t cuda_graph_exec_ = nullptr;

  // Input buffer
  TPinnedVector<float> policy_input_buffer_;

  // Action output buffer
  TPinnedVector<float> action_buffer_;

  TPinnedVector<float> past_key_values_buffer_;
  TPinnedVector<float> present_key_values_buffer_;
  TPinnedVector<float> cache_valid_buffer_;
  TPinnedVector<float> present_cache_valid_buffer_;
  TPinnedVector<float> abs_position_buffer_;
  TPinnedVector<float> present_abs_position_buffer_;

  // State
  bool initialized_ = false;
  bool graph_captured_ = false;
  bool kv_cache_enabled_ = false;
  size_t rope_max_seq_len_ = 0;
  size_t rope_reset_margin_ = 1024;
};

#endif // POLICY_ENGINE_HPP
