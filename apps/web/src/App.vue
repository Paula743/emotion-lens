<script setup>
import { ref } from 'vue'
import HomeView from './views/HomeView.vue'
import DetectorView from './views/DetectorView.vue'

const CLAVE = 'nombre'

// sessionStorage se borra al cerrar la pestaña, no se usa base de datos.
function leerNombre() {
  try {
    return sessionStorage.getItem(CLAVE) ?? ''
  } catch {
    return ''
  }
}

const nombre = ref(leerNombre())

function ingresar(valor) {
  nombre.value = valor
  try {
    sessionStorage.setItem(CLAVE, valor)
  } catch {
    // Si el navegador bloquea el almacenamiento, el nombre queda en memoria.
  }
}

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
