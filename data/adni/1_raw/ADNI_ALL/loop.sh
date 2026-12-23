#!/usr/bin/env bash
set -euo pipefail

ZIP_FILE="ADNI_ALL_dataset.zip"
OUT_DIR="./extracted_subjects"
DONE_LOG="./completed_subjects.log"
MIN_FREE_GB=25   # Stop extracting if Mac free space drops below 25 GB (set to 0 to disable)

mkdir -p "$OUT_DIR"
touch "$DONE_LOG"

while IFS= read -r subject <&3; do
    [[ -z "$subject" ]] && continue

    if grep -Fxq "$subject" "$DONE_LOG"; then
        echo "Skipping $subject (already extracted)"
        continue
    fi

    # Check available disk space (macOS df -g reports 1G blocks in column 4)
    if (( MIN_FREE_GB > 0 )); then
        free_gb=$(df -g "$OUT_DIR" | awk 'NR==2 {print $4}')
        if (( free_gb < MIN_FREE_GB )); then
            echo "Stopping: Only ${free_gb} GB free (threshold: ${MIN_FREE_GB} GB)."
            echo "Move extracted folders out of $OUT_DIR/ADNI, then re-run ./loop.sh to resume."
            exit 0
        fi
    fi

    echo "Extracting subject: $subject ..."
    unzip -oq "$ZIP_FILE" "ADNI/${subject}/*" -d "$OUT_DIR" < /dev/null

    echo "$subject" >> "$DONE_LOG"
done 3< subjects.txt

echo "Done!"
