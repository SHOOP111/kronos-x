"""Verify the hosted Stage 6 report, including which backend actually did I/O."""
import json
import sys

mode = sys.argv[1]
r = json.load(sys.stdin)
assert r['failures'] == r['io_errors'] == r['io_fd_delta'] == r['io_ring_maps_live'] == 0, r
assert r['io_completed'] == r['io_submitted'] > 0, r
assert r['io_bytes'] == 2 * min(r['cores'], 8) * 65537, r
assert r['io_idle_wakes'] == min(r['cores'], 8), r
assert r['tot_fibers'] >= r['io_idle_wakes'] > 0 and r['tot_switches'] >= r['tot_fibers'], r
assert r['tot_preempts'] >= r['io_async_preempts'] and r['tot_reactor_parks'] > 0, r
assert r['io_async_enabled'] and r['io_async_preempts'] > 0, r
if mode == 'epoll':
    assert r['io_uring_workers'] == r['io_cqes'] == 0 and r['io_epoll_arms'] and r['io_file_ops'], r
elif mode == 'uring':
    assert r['io_uring_workers'] == r['cores'] and r['io_cqes'] > 0, r
else:
    raise ValueError(mode)
print(mode, {k: r[k] for k in ('cores','io_bytes','io_cqes','io_epoll_arms','io_completed','io_async_preempts')})
