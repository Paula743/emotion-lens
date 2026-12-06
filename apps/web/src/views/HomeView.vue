<script setup>
import { computed, ref } from 'vue'
import imagenInicio from '../assets/images/home.png'

const emit = defineEmits(['ingresar'])

const nombre = ref('')
const valido = computed(() => nombre.value.trim().length > 0)

function enviar() {
  if (valido.value) emit('ingresar', nombre.value.trim())
}
</script>

<template>
  <main class="inicio">
    <form class="tarjeta" @submit.prevent="enviar">
      <div class="tarjeta__portada">
        <img :src="imagenInicio" alt="Ilustración de bienvenida a EmotionLens" />
      </div>

      <div class="tarjeta__cuerpo">
        <h1 class="marca">EmotionLens</h1>
        <p class="lema">Mira a la cámara y descubre qué emoción predomina</p>
        <input
          v-model="nombre"
          class="campo"
          type="text"
          placeholder="Nombre ..."
          aria-label="Nombre"
          maxlength="30"
          autocomplete="off"
        />
        <p class="aviso">
          Al ingresar das tu consentimiento para grabar tu rostro con tu Webcam
        </p>
        <button class="boton" type="submit" :disabled="!valido">Ingresar</button>
      </div>
    </form>
  </main>
</template>
