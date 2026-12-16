import { defineConfig } from 'astro/config';

export default defineConfig({
  site: 'https://metabreak.dev',
  output: 'static',
  build: {
    format: 'directory'
  }
});
