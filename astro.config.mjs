import { defineConfig } from 'astro/config';

export default defineConfig({
  site: 'https://metabreak.gg',
  output: 'static',
  build: {
    format: 'directory'
  }
});
