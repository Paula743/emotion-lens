<script setup>
/**
 * Componente raíz: administra el nombre de sesión en sessionStorage y alterna
 * entre la pantalla de bienvenida (HomeView) y el detector (DetectorView).
 */
import { ref } from 'vue'
import HomeView from './views/HomeView.vue'
import DetectorView from './views/DetectorView.vue'

const CLAVE = 'nombre'

/** Recupera el nombre guardado en la pestaña actual (se borra al cerrarla). */
function leerNombre() {
  try {
    return sessionStorage.getItem(CLAVE) ?? ''
  } catch {
    return ''
  }
}

const nombre = ref(leerNombre())

/** Guarda el nombre ingresado para habilitar la vista del detector. */
function ingresar(valor) {
  nombre.value = valor
  try {
    sessionStorage.setItem(CLAVE, valor)
  } catch {
    // Si el navegador bloquea el almacenamiento, el nombre queda en memoria.
  }
}

/** Limpia el nombre actual para regresar a la pantalla de inicio. */
function volverAlInicio() {
  nombre.value = ''
  try {
    sessionStorage.removeItem(CLAVE)
  } catch {
    // Sin almacenamiento disponible: basta con limpiar la memoria.
  }
}
</script>

<template>
  <DetectorView v-if="nombre" :nombre="nombre" @volver="volverAlInicio" />
  <HomeView v-else @ingresar="ingresar" />
</template>
