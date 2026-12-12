#!/usr/bin/env bash
# Source from a study driver. Never change devices or launch during an observed busy interval.
wait_stitch_device() {
    local device=$1 phase=$2 free util ready=0 attempts=0
    echo "$(date -Is) waiting for $phase on $device"
    while (( ready < 6 )); do
        sleep 10
        attempts=$((attempts+1))
        if read -r free util < <(nvidia-smi -i "$device" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ,) &&
            [[ $free =~ ^[0-9]+$ && $util =~ ^[0-9]+$ ]] &&
            (( free >= 68000 && util <= 5 )); then
            ready=$((ready+1))
        else
            ready=0
        fi
        if (( attempts == 1 || attempts % 6 == 0 || ready == 6 )); then
            echo "$(date -Is) $phase sample=$attempts free=${free:-unknown} util=${util:-unknown} consecutive=$ready"
        fi
    done
}
