FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-21-jre xvfb x11vnc novnc websockify openbox xdotool imagemagick fonts-dejavu-core \
    ca-certificates curl procps && rm -rf /var/lib/apt/lists/*
COPY start.sh /start.sh
CMD ["bash", "/start.sh"]
