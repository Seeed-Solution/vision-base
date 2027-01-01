#!/usr/bin/env bash
# Smoke test of an app-echo image: smoke-echo.sh IMAGE
# Runs vb-runtime alone, then the whole stack against a real broker.
set -euo pipefail
image=$1 tmp=$(mktemp -d) id=vb-smoke-$$
trap 'docker rm -f "$id-app" "$id-mqtt" >/dev/null 2>&1 || true; rm -rf "$tmp"' EXIT
fixtures=$(cd "$(dirname "$0")/../contracts/fixtures/vb" && pwd)

status=0
docker run --rm -v "$fixtures:/fixtures:ro" --entrypoint timeout "$image" -s INT 5 /opt/vb/bin/vb-runtime \
  --standalone --config /fixtures/standalone_synthetic.json --output jsonl --frame-every 1 > "$tmp/out.jsonl" || status=$?
[ "$status" = 124 ]   # still running when timeout stopped it
for stream in cam-a cam-b; do
  frames=$(grep '"vb.frame/1"' "$tmp/out.jsonl" | grep -c "\"$stream\"")
  echo "standalone $stream: $frames frames"
  [ "$frames" -ge 20 ]
done

cat > "$tmp/config.json" <<'JSON'
{"schema": "vb.config/1", "device_id": "smoke",
 "backend": {"name": "synthetic", "model_path": "/dev/null", "input_size": [640, 640]},
 "mqtt": {"host": "127.0.0.1", "port": 18899, "topic_root": "smoke/vb"}, "health": {"port": 18098},
 "streams": [{"stream_id": "syn", "url": "synthetic://?w=320&h=240&fps=15&boxes=2"}],
 "app": {"module": "vision_base.hooks:EchoApp"}}
JSON
chmod -R a+rX "$tmp"
docker run -d --name "$id-mqtt" -p 127.0.0.1:18899:1883 eclipse-mosquitto:2.0 mosquitto -c /mosquitto-no-auth.conf >/dev/null
docker run -d --name "$id-app" --network host -v "$tmp/config.json:/config.json:ro" "$image" --config /config.json >/dev/null
docker exec "$id-mqtt" mosquitto_sub -t 'smoke/vb/results/syn' -C 3 -W 30 > "$tmp/results" || { docker logs "$id-app"; exit 1; }
[ "$(grep -c '"detections":\[{' "$tmp/results")" = 3 ]
curl -fsS 127.0.0.1:18098/healthz | grep -q '"status":"ok"'
echo "orchestrated: 3 results over MQTT, healthz ok"
