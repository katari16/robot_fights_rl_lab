"""State machines for resolving controller button chords."""

class AXChordResolver:
    """Resolve A+X without stealing the A+B+X+Y start/stop chord.

    A+X fires after ``grace_s`` while held, or on release if the chord was
    observed for less than the grace interval. If B or Y joins the chord, the
    pending A+X event is cancelled until A and X have both been released.
    """

    def __init__(self, grace_s: float = 0.12):
        if grace_s < 0.0:
            raise ValueError("grace_s must be non-negative")
        self.grace_s = grace_s
        self.pending_since: float | None = None
        self.consumed = False
        self.suppress_until_release = False
        self.last_trigger: str | None = None

    @property
    def blocks_single_buttons(self) -> bool:
        """Whether A/X single-button actions must remain suppressed."""
        return (
            self.pending_since is not None
            or self.consumed
            or self.suppress_until_release
        )

    def update(
        self,
        *,
        a_pressed: bool,
        b_pressed: bool,
        x_pressed: bool,
        y_pressed: bool,
        now: float,
    ) -> bool:
        """Consume one button-state sample and return whether A+X fired."""
        self.last_trigger = None
        start_combo = a_pressed and b_pressed and x_pressed and y_pressed
        if start_combo:
            self.suppress_until_release = True
        elif self.suppress_until_release and not a_pressed and not x_pressed:
            self.suppress_until_release = False

        ax_only = (
            a_pressed
            and x_pressed
            and not b_pressed
            and not y_pressed
            and not self.suppress_until_release
        )
        ax_event = False

        if ax_only:
            if not self.consumed:
                if self.pending_since is None:
                    self.pending_since = now
                elif now - self.pending_since >= self.grace_s:
                    ax_event = True
                    self.last_trigger = "held"
                    self.consumed = True
                    self.pending_since = None
        else:
            # A short chord may only be visible for one manager-loop sample.
            # Fire it when either A or X is released unless B/Y joined it.
            if (
                self.pending_since is not None
                and not self.consumed
                and not self.suppress_until_release
                and not b_pressed
                and not y_pressed
            ):
                ax_event = True
                self.last_trigger = "released"
                self.consumed = True
            self.pending_since = None

        if not a_pressed and not x_pressed:
            self.consumed = False

        return ax_event

class SingleDoubleClickResolver:
    """Resolve one physical button into delayed-single and immediate-double clicks.

    A single click is emitted only after ``double_click_s`` expires. If a
    second rising edge arrives inside that window, the pending single click is
    cancelled and one double-click event is emitted instead.
    """

    def __init__(self, double_click_s: float = 0.35):
        if double_click_s <= 0.0:
            raise ValueError("double_click_s must be positive")
        self.double_click_s = double_click_s
        self._was_pressed = False
        self._pending_click_at: float | None = None

    def update(self, *, pressed: bool, now: float) -> str | None:
        """Return ``"single"``, ``"double"``, or ``None`` for this sample."""
        rising_edge = bool(pressed) and not self._was_pressed
        self._was_pressed = bool(pressed)

        if rising_edge:
            if self._pending_click_at is not None:
                elapsed = now - self._pending_click_at
                if elapsed <= self.double_click_s:
                    self._pending_click_at = None
                    return "double"

                # The previous click is now a single. Keep this new click
                # pending so it can still form the start of another pair.
                self._pending_click_at = now
                return "single"

            self._pending_click_at = now
            return None

        if (
            self._pending_click_at is not None
            and now - self._pending_click_at > self.double_click_s
        ):
            self._pending_click_at = None
            return "single"

        return None
