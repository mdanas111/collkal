# Collkal production image: Node.js 22 Express proxy + Vite SPA + Python 3 vector engine (+ g++ for C++20 QuickStart)
FROM oven/bun:1-slim AS bun-bin

FROM node:22-bookworm-slim

COPY --from=bun-bin /usr/local/bin/bun /usr/local/bin/bun

RUN apt-get update \
  && apt-get install -y --no-install-recommends python3 g++ ca-certificates \
  && rm -rf /var/lib/apt/lists/* 

WORKDIR /app

# Install locked JS dependencies via bun.lock
COPY package.json bun.lock ./
RUN bun install --frozen-lockfile

# Copy application source, Python engine, and C++20 headers/examples
COPY . .

# Build production frontend bundle into dist/
RUN npm run build

# Ensure persistent data directory exists
RUN mkdir -p /data

ENV NODE_ENV=production \
    COLLKAL_HOST=0.0.0.0 \
    PORT=3000 \
    COLLKAL_DATA_DIR=/data

EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:' + (process.env.PORT || 3000) + '/api/health').then(r => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"

CMD ["npm", "start"]
