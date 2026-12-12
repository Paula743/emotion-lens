/**
 * Punto de entrada del cliente web: registra estilos globales y monta la app Vue.
 */
import { createApp } from 'vue'
import App from './App.vue'
import './assets/styles/main.css'

createApp(App).mount('#app')
