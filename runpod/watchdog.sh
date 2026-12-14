#!/bin/bash
# Hard spending limit: stop this pod after HOURS, whatever the jobs are doing. /workspace survives a stop.
# Uses the pod's own RUNPOD_API_KEY (in /etc/rp_environment); in-pod runpodctl answered "Unauthorized" in testing.
# Usage: setsid nohup bash runpod/watchdog.sh 25 > logs/watchdog.log 2>&1 < /dev/null &
set -u
HOURS=$1
set -a; [ -f /etc/rp_environment ] && . /etc/rp_environment; set +a
act() {
  curl -s -o /dev/null -w "%{http_code}" -X POST "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" \
    -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" -d "{\"action\":\"$1\"}"
}
# "start" is invalid on a running pod: 409 proves the key may act on this pod without changing anything.
code=$(act start); [ "$code" = 409 ] || { echo "key check failed: HTTP $code (want 409); auto-stop NOT armed"; exit 1; }
echo "armed $(date -u): stop in $HOURS h"
sleep "$(awk "BEGIN{print int($HOURS*3600)}")"
echo "deadline $(date -u)"
until [ "$(act stop)" = 200 ]; do sleep 20; done
