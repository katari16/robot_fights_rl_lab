"""Independent per-world resets to validated, physically settled starts."""

import torch
import warp as wp


class Starts:
    def __init__(self, m):
        self.m = m
        a = m.a
        tr = a.tracker
        self.tensors = []

        def remember(x, groups=1):
            if x.dtype != torch.float32 or not x.is_contiguous():
                raise ValueError(f"Invalid reset view {x.shape} {x.dtype}")
            self.tensors.append((x, x.clone(), x.numel() // (groups * a.n)))

        # Every state integrated or reused at the next step. Warp recomputes
        # constraints, contacts, accelerations and transforms in mw.step.
        for x in (
            a.q,
            a.v,
            wp.to_torch(a.d.qacc_warmstart),
            wp.to_torch(a.d.time),
            a.ctrl,
            a.geom,
            a.previous,
            tr.last,
            tr.axes,
            tr.position,
            a.lane,
            a.safety,
        ):
            remember(x)
        remember(tr.cache, 12)
        # One full delay window fits inside the last nominal control frame.
        # All slots contain a settled target regardless of the shared ring cursor.
        remember(a.history, len(a.history))
        self.tensors[-1][1].copy_(a.targets[None].expand_as(a.history))
        self.totals = torch.zeros(a.n, 8, device=a.q.device)
        self.bad = torch.zeros_like(a.done)

    def recycle(self):
        m = self.m
        a = m.a
        reset = a.done
        mask = reset.repeat_interleave(2)
        points = a.score[:, 0].view(-1, 2)
        lost = a.lost.view(-1, 2)
        result = torch.where(
            lost.any(1),
            lost[:, 1].float() - lost[:, 0].float(),
            (points[:, 0] - points[:, 1]).sign(),
        )
        self.totals.add_(
            torch.stack(
                (
                    result > 0,
                    result < 0,
                    result == 0,
                    points[:, 0],
                    points[:, 1],
                    lost[:, 0],
                    lost[:, 1],
                    m.elapsed[::2],
                ),
                1,
            )
            * reset[:, None]
        )
        self.bad.logical_or_((a.lane[:, 9].view(-1, 2) > 0).any(1))
        for dst, src, width in self.tensors:
            a.k.launch("restore", dst.numel(), dst, src, reset, dst.numel(), width, a.n)
        for x in (
            a.tracker.skill,
            a.tracker.frame,
            m.hold,
            m.cycle,
            m.elapsed,
            m.recent,
            m.previous_points,
            m.delta,
            m.fallen,
            a.lost,
            a.active,
        ):
            x.masked_fill_(mask, 0)
        if a.tracker.short is not None:
            a.tracker.short.masked_fill_(mask, False)
        a.score.masked_fill_(mask[:, None], 0)
        a.done.zero_()
        # The previous reward and terminal flag travel with the first new state.
