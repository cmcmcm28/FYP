# Shared setup for the SLURM job scripts; not a job itself. Avoids the NumPy crash on the DICC GPU nodes
# (reason in no_backtrace.c) and stops the job with a message if that is not possible.
# Use, from the project root, with PY = the Python the job will run:
#   PY=/path/to/python
#   source scripts/dicc_node_setup.sh

ulimit -c 0                          # no core files (several GB each) if a program crashes

_stop() { echo "ERROR (dicc_node_setup.sh): $*" >&2; exit 3; }

_src="$PWD/scripts/no_backtrace.c"
_lib="$PWD/build/libno_backtrace.so"

# 1 build the library if it is missing. Array tasks may do this at the same moment, so each builds
#   under its own temporary name and then renames it: no task can load a half-written file.
if [[ ! -f "$_lib" ]]; then
    [[ -f "$_src" ]] || _stop "$_src not found; start the job from the project root"
    command -v gcc >/dev/null || _stop "gcc not found on $HOSTNAME, so $_lib cannot be built"
    mkdir -p "$PWD/build" || _stop "cannot create $PWD/build"
    _tmp="$_lib.$HOSTNAME.$$"
    gcc -shared -fPIC -O2 -o "$_tmp" "$_src" || _stop "gcc could not build $_lib (its message is above)"
    mv -f "$_tmp" "$_lib" || _stop "cannot create $_lib"
    echo "built $_lib"
fi

# 2 does it load? The system only prints a warning (and carries on without it) if it does not.
if ! _msg="$(LD_PRELOAD="$_lib" /bin/true 2>&1)" || [[ -n "$_msg" ]]; then
    _stop "$_lib does not load: $_msg. Delete it and submit the job again to rebuild it"
fi

# 3 use it for everything this job starts (once: slurm_dev_set.sh calls slurm_av_seg.sh)
if [[ ":${LD_PRELOAD:-}:" != *":$_lib:"* ]]; then
    export LD_PRELOAD="$_lib${LD_PRELOAD:+:$LD_PRELOAD}"
fi

# 4 the calculation that crashed, with the job's own Python
"${PY:?set PY to the Python of the job before sourcing dicc_node_setup.sh}" -c '
import numpy as np
a = np.zeros((200, 200, 200), np.int16)
b = (a + 1000.0) / 1600.0
' || _stop "the NumPy check failed or crashed with $PY on $HOSTNAME, even with LD_PRELOAD=$LD_PRELOAD. Not starting the case"
echo "node setup OK: NumPy check passed, LD_PRELOAD=$LD_PRELOAD"
