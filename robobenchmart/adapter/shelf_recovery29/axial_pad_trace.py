"""Per-offset evidence for passive can probes; no changes to contact decisions."""
from recovery import Rejected


def trace_call(row,shift,check,observer):
    entry=dict(shift=shift,status='incomplete',samples=[])
    row.setdefault('axial_pad_trials',[]).append(entry)

    def record(contact):
        observer(contact)
        entry['samples'].append(dict(contact))

    try:
        pads=check(record)
    except Rejected as exc:
        entry.update(status='rejected',reason=str(exc))
        raise
    entry.update(status='passed',pads=pads)
    return pads
