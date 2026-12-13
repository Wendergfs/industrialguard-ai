FROM node:24.24.0-alpine3.23 AS build

WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY index.html .
COPY postcss.config.js tailwind.config.ts tsconfig*.json vite.config.ts ./
COPY src ./src
RUN npm run build

FROM nginx/nginx-unprivileged:1.30.9-alpine3.24
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 8080
HEALTHCHECK --interval=20s --timeout=3s --start-period=5s --retries=3 \
  CMD wget --spider -q http://127.0.0.1:8080/ || exit 1
