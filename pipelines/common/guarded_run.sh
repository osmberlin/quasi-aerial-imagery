#!/bin/zsh
# Run one heavy command under a watchdog; on a Mac also keep it awake while it runs.
# Usage: guarded_run.sh <log_dir> <command> [args...]
# Every 5 s it logs disk, the command's memory (whole process tree), reclaimable system memory and
# swap to <log_dir>/monitor.log and kills the command when any limit is crossed (exit code 99).
# Limits (override via environment). Background: R-083, a run without working limits froze the Mac.
# When the Linux kernel itself kills a process of the command for lack of memory, that counts as crossing a limit too.
# On Linux "available" is MemAvailable or, in a container with a smaller limit, what is left of that limit.
case "${1:-}" in -h|--help|"") sed -n '2,/^case /p' $0 | sed '$d' | sed 's/^# \{0,1\}//'; exit 0;; esac
set -u
LOGDIR=$1; shift
MAX_RSS_MB=${MAX_RSS_MB:-8000}       # memory of the command and its children
MIN_AVAIL_MB=${MIN_AVAIL_MB:-2500}   # free + inactive + speculative + purgeable
MAX_SWAP_GROWTH_MB=${MAX_SWAP_GROWTH_MB:-3000}
MIN_FREE_GB=${MIN_FREE_GB:-15}
mkdir -p "$LOGDIR"; MON="$LOGDIR/monitor.log"
if [ "$(uname)" = Darwin ]; then
  AWAKE=(caffeinate -i)
  swap_mb() { sysctl -n vm.swapusage | awk '{gsub("M","",$6); printf "%d", $6}'; }
  avail_mb() { vm_stat | awk '/Pages (free|inactive|speculative|purgeable)/{gsub("\\.","",$NF); s+=$NF} END{printf "%d", s*16/1024}'; }
else
  AWAKE=()
  swap_mb() { awk '/^SwapTotal/{t=$2} /^SwapFree/{f=$2} END{printf "%d", (t-f)/1024}' /proc/meminfo; }
  avail_mb() {
    local host=$(awk '/^MemAvailable/{printf "%d", $2/1024}' /proc/meminfo) cg=/sys/fs/cgroup limit used
    limit=$(cat $cg/memory.max 2>/dev/null || echo max)
    [ "$limit" = max ] && { echo $host; return; }
    # file cache that the kernel can drop counts as available
    used=$(( $(cat $cg/memory.current) - $(awk '$1=="inactive_file" || $1=="active_file"{s+=$2} END{printf "%d", s}' $cg/memory.stat) ))
    local left=$(( (limit - used) / 1048576 ))
    echo $(( left < host ? left : host ))
  }
fi
# processes that the kernel killed in this container so far; 0 on a Mac
oom_kills() { [ -r /sys/fs/cgroup/memory.events ] && awk '$1=="oom_kill"{n=$2} END{print n+0}' /sys/fs/cgroup/memory.events || echo 0; }
SWAP0=$(swap_mb); OOM0=$(oom_kills)
$AWAKE "$@" > "$LOGDIR/stdout.log" 2>&1 &
PID=$!
tree_rss_mb() {  # sum RSS over PID and all descendants
  ps -axo pid=,ppid=,rss= | awk -v root=$PID '{pp[$1]=$2; r[$1]=$3} END{for(p in pp){q=p; while(q!=root && q in pp && q!=1) q=pp[q]; if(q==root) s+=r[p]} printf "%d", s/1024}'
}
kill_tree() {  # the command and all descendants, parents first so that nothing is started again
  local p; for p in $(ps -axo pid=,ppid= | awk -v root=$PID '{pp[$1]=$2} END{print root; for(p in pp){q=p; while(q!=root && q in pp && q!=1) q=pp[q]; if(q==root && p!=root) print p}}'); do
    kill -KILL $p 2>/dev/null; done
}
trap 'kill_tree; exit 143' TERM INT
echo "$(date '+%F %T') start pid=$PID limits rss=$MAX_RSS_MB avail=$MIN_AVAIL_MB swap_growth=$MAX_SWAP_GROWTH_MB disk=$MIN_FREE_GB cmd=$1" >> "$MON"
KILLED=0
while kill -0 $PID 2>/dev/null; do
  free_gb=$(df -Pk "$LOGDIR" | awk 'NR==2{printf "%d", $4/1048576}')
  rss=$(tree_rss_mb)
  avail=$(avail_mb)
  swapg=$(( $(swap_mb) - SWAP0 ))
  echo "$(date '+%F %T') disk_free_gb=$free_gb rss_mb=$rss avail_mb=$avail swap_growth_mb=$swapg" >> "$MON"
  if [ "$free_gb" -lt "$MIN_FREE_GB" ] || [ "$rss" -gt "$MAX_RSS_MB" ] || [ "$avail" -lt "$MIN_AVAIL_MB" ] || [ "$swapg" -gt "$MAX_SWAP_GROWTH_MB" ]; then
    echo "$(date '+%F %T') WATCHDOG KILL" >> "$MON"
    kill_tree; KILLED=1; break
  fi
  # check every 5 s, but return as soon as the command ends (short jobs waited up to 5 s before)
  for ((i=0; i<25; i++)); do kill -0 $PID 2>/dev/null || break; sleep 0.2; done
done
wait $PID 2>/dev/null; RC=$?
if [ $KILLED = 0 ] && [ $RC != 0 ] && [ $(oom_kills) -gt $OOM0 ]; then
  echo "$(date '+%F %T') WATCHDOG KILL by the kernel: out of memory" >> "$MON"; KILLED=1
fi
[ $KILLED = 1 ] && RC=99
echo "$(date '+%F %T') end rc=$RC peak_rss_mb=$(awk -F'rss_mb=' 'NF>1{split($2,a," "); if(a[1]+0>m)m=a[1]+0} END{print m+0}' "$MON")" >> "$MON"
exit $RC
