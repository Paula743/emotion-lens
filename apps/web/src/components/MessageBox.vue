<script setup>
/**
 * Caja de estado accesible para avisos de cámara y resultado.
 */
defineProps({
  texto: { type: String, required: true },
})
</script>

<template>
  <p class="caja-mensaje" aria-live="polite">{{ texto }}</p>
</template>
