/**
 * Configuración de Vite para el cliente web de EmotionLens.
 * Habilita Vue y fija el puerto 5173 para coincidir con el CORS por defecto de la API.
 */
import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: { port: 5173 },
})
