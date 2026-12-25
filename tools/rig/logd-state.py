#!/usr/bin/env python3
"""When the guest's new programs hang because logd takes no log (seen once, 2026-12-25): what blocks logd's drain queues. All through
the file mailbox, since nothing in the guest starts any more. Prints logd's threads with their user frames, then the state word of the
IO and memory drain queues -- suspended, owned by a thread that waits (a lost wake), or enqueued with no thread to run it (a lost
thread request) -- and the event word of each thread that waits for them.

  logd-state.py [--base ADDRESS]    --base: logd's load address, when no thread has a frame in logd
Offsets are iPadOS 27.0.1 (24A446) logd's: DRAIN_WAIT returns from the dispatch_sync that waits for a drain queue."""
import argparse, json, os, struct, subprocess, sys, tempfile

RIG = os.path.dirname(os.path.abspath(sys.argv[0]))
sys.path.insert(0, RIG)
import export
KCDATA_PY = os.environ.get('KCDATA_PY', '/root/gitrs/UniXNU/refer/xnu/tools/lldbmacros/kcdata.py')
DRAIN_WAIT, QUEUES, SIZE = 0x375c, {'io': 0x46b08, 'memory': 0x46b10}, 0x4c000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', type=lambda t: int(t, 16))
    args = parser.parse_args()
    pid = next(l.split()[0] for l in export.request(2, '')[0].decode(errors='replace').splitlines() if l.split()[2:] == ['logd'])
    path = tempfile.mktemp(suffix='.kcdata')
    subprocess.run([sys.executable, os.path.join(RIG, 'export.py'), 'stackshot', pid, path], check=True, stdout=subprocess.DEVNULL)
    shot = json.loads(subprocess.run([sys.executable, KCDATA_PY, path], capture_output=True, text=True, check=True).stdout)['kcdata_stackshot']
    task, clock = shot['task_snapshots'][pid], shot['mach_timebase_info']
    waits = {w['waiter']: w for w in task.get('thread_waitinfo') or []}
    base = args.base
    for thread in task['thread_snapshots'].values():
        for frame in thread.get('user_stack_frames') or []:
            if 0x100000000 <= frame['lr'] < 0x110000000 and frame['lr'] & 0xfff == DRAIN_WAIT & 0xfff and not base:
                base = frame['lr'] - DRAIN_WAIT

    def words(address, count):
        data, _ = export.request(4, pid, address, 8 * count)
        return struct.unpack(f'<{len(data) // 8}Q', data)

    print(f'logd {pid}, load address {base and hex(base)}, stackshot {path}')
    for tid, thread in task['thread_snapshots'].items():
        snap = thread['thread_snapshot']
        idle = (shot['mach_absolute_time'] - snap['ths_last_run_time']) * clock['numer'] / clock['denom'] / 1e9
        frames = [f['lr'] for f in thread.get('user_stack_frames') or []]
        print(f"  {tid} {thread.get('dispatch_queue_label', '')!r} state {snap['ths_state']:#x} last ran {idle:.1f} s ago:",
              *(f'logd+{f - base:#x}' if base and 0 <= f - base < SIZE else hex(f) for f in frames))
        if int(tid) in waits and waits[int(tid)]['context']:
            print(f"      waits at {waits[int(tid)]['context']:#x}: event word {words(waits[int(tid)]['context'], 1)[0] & 0xffffffff:#x} "
                  '(0xffffffff: not signalled; 0: signalled, the wake was lost)')
    if not base:
        sys.exit('no thread waits for a drain queue: nothing is wrong, or give --base')
    for name, offset in QUEUES.items():
        queue = words(base + offset, 1)[0]
        q = words(queue, 16)
        state = q[7]
        owner = state & 0xfffffffc
        print(f'{name} drain queue {queue:#x}: dq_state {state:#018x}: suspend count {state >> 58}{" inactive" if state >> 55 & 1 else ""}, '
              f'{"in barrier, " if state >> 54 & 1 else ""}{"enqueued, " if state >> 31 & 1 else ""}{"dirty, " if state >> 39 & 1 else ""}'
              f'drain owner {owner:#x} (a thread\'s port name)')
        print('   ', *(f'{w:#x}' for w in q))


main()
