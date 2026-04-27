#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-rosbot_offline_pack}"
IMAGE_NAME="${IMAGE_NAME:-rosbot:latest}"

echo "Preparing offline transfer package..."
mkdir -p "${OUTPUT_DIR}"

echo "Saving Docker image..."
docker save -o "${OUTPUT_DIR}/rosbot_image.tar" "${IMAGE_NAME}"

if [ -d "ros2_rag_db_v2" ]; then
  echo "Copying vector store..."
  rm -rf "${OUTPUT_DIR}/ros2_rag_db_v2"
  cp -r ros2_rag_db_v2 "${OUTPUT_DIR}/"
else
  echo "Warning: ros2_rag_db_v2 not found. The offline package will need an index before use."
fi

echo "Creating startup script..."
cat > "${OUTPUT_DIR}/start_offline.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-rosbot:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-rosbot}"
PORT="${PORT:-8000}"
GPU_ARGS="${DOCKER_GPU_ARGS:-}"

if ! docker images -q "${IMAGE_NAME}" >/dev/null 2>&1; then
  docker load -i rosbot_image.tar
fi

docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true
mkdir -p "$(pwd)/ros2_rag_db_v2"

# shellcheck disable=SC2086
docker run -d \
  --name "${CONTAINER_NAME}" \
  ${GPU_ARGS} \
  --add-host=host.docker.internal:host-gateway \
  -p "${PORT}:8000" \
  -v "$(pwd)/ros2_rag_db_v2:/app/ros2_rag_db_v2" \
  --restart unless-stopped \
  "${IMAGE_NAME}"

echo "ROSBOT is running at http://localhost:${PORT}"
sleep 2
docker logs -f "${CONTAINER_NAME}"
EOF

chmod +x "${OUTPUT_DIR}/start_offline.sh"
echo "Package ready: ${OUTPUT_DIR}"
