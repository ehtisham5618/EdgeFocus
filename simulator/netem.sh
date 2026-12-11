#!/bin/sh
# Emulate the WAN link between the edge device and the cloud with Linux tc/netem.
# Only traffic to the cloud host is shaped (u32 filter on its IP), so the local
# dashboard and the camera bridge are unaffected.
#
#   netem <profile> [cloud_host]     profiles: none | lan | broadband | lte | constrained
#
# Profile values are representative assumptions documented in docs/SIMULATOR.md:
#   lan          RTT   2 ms   uplink 100 Mbit/s  (edge server on the same LAN/Wi-Fi)
#   broadband    RTT  30 ms   uplink  20 Mbit/s  (fixed broadband to a regional cloud)
#   lte          RTT  60 ms   uplink  10 Mbit/s  (4G/LTE)
#   constrained  RTT 150 ms   uplink   2 Mbit/s, 0.5% loss (congested / 3G-class link)
# Jitter is deliberately not emulated: netem jitter reorders packets inside a
# TCP stream, which inflates latency through retransmissions in a way real
# access networks (which preserve order) do not.
set -e
PROFILE=${1:-none}
CLOUD=${2:-cloud}
DEV=eth0
tc qdisc del dev $DEV root 2>/dev/null || true
[ "$PROFILE" = "none" ] && { echo "netem: cleared"; exit 0; }

case "$PROFILE" in
  lan)         ARGS="delay 2ms rate 100mbit" ;;
  broadband)   ARGS="delay 30ms rate 20mbit" ;;
  lte)         ARGS="delay 60ms rate 10mbit" ;;
  constrained) ARGS="delay 150ms loss 0.5% rate 2mbit" ;;
  *) echo "unknown profile $PROFILE"; exit 1 ;;
esac
IP=$(getent hosts "$CLOUD" | awk '{print $1}' | head -n1)
[ -z "$IP" ] && { echo "cannot resolve $CLOUD"; exit 1; }
tc qdisc add dev $DEV root handle 1: prio bands 3 priomap 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
tc qdisc add dev $DEV parent 1:3 handle 30: netem $ARGS limit 10000
tc filter add dev $DEV protocol ip parent 1:0 prio 1 u32 match ip dst "$IP"/32 flowid 1:3
echo "netem: $PROFILE ($ARGS) applied to traffic towards $CLOUD ($IP)"
