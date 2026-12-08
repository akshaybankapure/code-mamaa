import { defineConfig } from 'vite';
import laravel from 'laravel-vite-plugin';
import react from '@vitejs/plugin-react';

export default defineConfig({
    plugins: [
        laravel({
            input: 'resources/js/app.jsx',
            refresh: true,
        }),
        react(),
    ],
    // The code runner starts its Web Workers from files served at /runner/ (copied there by
    // `npm run runner:assets`), so Vite must leave the package's worker URLs alone.
    optimizeDeps: {
        exclude: ['@neuralinc1/code-runner'],
    },
});
