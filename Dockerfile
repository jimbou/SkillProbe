FROM node:20-bookworm-slim

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    git \
    python3 \
    python3-venv \
    python3-pip \
    curl \
    jq \
    ripgrep \
    fd-find \
    && rm -rf /var/lib/apt/lists/*

# Install pi coding agent globally
RUN npm install -g @mariozechner/pi-coding-agent@0.62.0

# Create workspace user (avoid running as root)
RUN useradd -m -s /bin/bash agent
USER agent
WORKDIR /home/agent

# Set up pi directory structure
RUN mkdir -p /home/agent/.pi/agent/bin \
             /home/agent/.pi/agent/extensions \
             /home/agent/.pi/agent/skills \
             /home/agent/.pi/agent/sessions \
             /home/agent/.pi/agent/.pi-traces/runs

# Python venv for analysis scripts
RUN python3 -m venv /home/agent/.pi/agent/.venv \
    && /home/agent/.pi/agent/.venv/bin/pip install --no-cache-dir openai

# Copy analysis toolkit
COPY --chown=agent:agent bin/ /home/agent/.pi/agent/bin/
COPY --chown=agent:agent extensions/ /home/agent/.pi/agent/extensions/

# Make pi-trace-run executable
RUN chmod +x /home/agent/.pi/agent/bin/pi-trace-run

# Config files are mounted at runtime (models.json, auth.json, settings.json)
# Skills are mounted at runtime
# The test workspace is mounted at /workspace

ENV PATH="/home/agent/.pi/agent/.venv/bin:/home/agent/.pi/agent/bin:${PATH}"
ENV PI_BIN="pi"

WORKDIR /workspace

ENTRYPOINT ["/bin/bash"]
