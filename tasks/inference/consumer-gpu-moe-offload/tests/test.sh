#!/bin/bash
# Run the task grader, then score its measured result with the frozen v1.2 reference.
bash /tests/grade_task.sh
code=$?
py=""
for c in /opt/conda/bin/python3 /usr/local/bin/python3 /usr/bin/python3 python3 python; do
    if command -v "$c" >/dev/null 2>&1; then py="$c"; break; fi
done
if [ -n "$py" ] && "$py" -I /tests/frontier_score.py /tests/frontier_score.json /logs/verifier; then
    :
else
    echo "frontier_score: could not apply the reward rule; reward 0" >&2
    mkdir -p /logs/verifier
    if [ -f /logs/verifier/reward.json ] && [ ! -f /logs/verifier/reward_grader.json ]; then
        cp /logs/verifier/reward.json /logs/verifier/reward_grader.json
    fi
    printf '{"reward": 0.0, "valid": 0}\n' > /logs/verifier/reward.json
    if [ -f /logs/verifier/reward.txt ]; then printf '0.0\n' > /logs/verifier/reward.txt; fi
fi
exit "$code"
