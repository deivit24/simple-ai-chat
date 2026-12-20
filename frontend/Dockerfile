# syntax=docker/dockerfile:1
FROM node:24-alpine AS base
WORKDIR /app
COPY package.json package-lock.json* ./
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi

# Local development: Vite dev server with hot reload (source is bind-mounted).
FROM base AS dev
CMD ["npm", "run", "dev"]

FROM base AS build
COPY . .
RUN npm run build

# Production: static files served by nginx, behind Traefik.
FROM nginx:1.29-alpine AS prod
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
