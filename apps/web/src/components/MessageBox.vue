<script setup>
defineProps({
  texto: { type: String, required: true },
})
</script>

<template>
  <p class="caja-mensaje" aria-live="polite">{{ texto }}</p>
</template>
