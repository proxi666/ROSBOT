#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${IMAGE_NAME:-rosbot:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-rosbot}"
PORT="${PORT:-8000}"
GPU_ARGS="${DOCKER_GPU_ARGS:-}"

if ! docker images -q "${IMAGE_NAME}" >/dev/null 2>&1; then
  echo "Image '${IMAGE_NAME}' not found. Run ./deploy.sh first."
  exit 1
fi

if [ "$(docker ps -aq -f name="^/${CONTAINER_NAME}$")" ]; then
  echo "Stopping existing ${CONTAINER_NAME} container..."
  docker rm -f "${CONTAINER_NAME}"
fi

mkdir -p "$(pwd)/ros2_rag_db_v2"

echo "Starting ${CONTAINER_NAME} from ${IMAGE_NAME}..."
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
