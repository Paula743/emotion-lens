<script setup>
/**
 * Tarjeta individual de emoción con icono, porcentaje entero y barra de progreso.
 * Utiliza la variable CSS `--color` para adaptar el estilo cuando está activa o destacada.
 */
defineProps({
  emocion: { type: Object, required: true },
  porcentaje: { type: Number, default: 0 },
  destacada: { type: Boolean, default: false },
})
</script>

<template>
  <article
    class="emocion"
    :class="{ 'emocion--activa': porcentaje > 0, 'emocion--destacada': destacada }"
    :style="{ '--color': emocion.color }"
  >
    <img class="emocion__imagen" :src="emocion.imagen" alt="" />
    <h2 class="emocion__nombre">{{ emocion.nombre }}</h2>
    <p class="emocion__valor">{{ porcentaje }}%</p>
    <div
      class="emocion__pista"
      role="progressbar"
      :aria-label="emocion.nombre"
      :aria-valuenow="porcentaje"
      aria-valuemin="0"
      aria-valuemax="100"
    >
      <div class="emocion__avance" :style="{ width: porcentaje + '%' }"></div>
    </div>
  </article>
</template>
