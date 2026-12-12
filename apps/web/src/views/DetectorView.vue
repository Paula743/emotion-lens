<script setup>
/**
 * Vista principal del detector: muestra el video en vivo, los mensajes de estado,
 * la emoción predominante y el desglose de porcentajes por emoción.
 */
import { computed, onMounted, ref } from 'vue'
import EmotionBar from '../components/EmotionBar.vue'
import MessageBox from '../components/MessageBox.vue'
import { useDetector } from '../composables/useDetector'
import { EMOCIONES } from '../data/emotions'
import { emocionPredominante } from '../utils/percentages'

const props = defineProps({
  nombre: { type: String, required: true },
})

const emit = defineEmits(['volver'])

const video = ref(null)
const { mensaje, porcentajes, error, iniciar } = useDetector(video)

const predominante = computed(() => emocionPredominante(porcentajes.value, EMOCIONES))

// Texto personalizado mostrado debajo del recuadro de video
const resultado = computed(() =>
  predominante.value
    ? `${props.nombre}, tu emoción predominante es ${predominante.value.nombre}`
    : `${props.nombre}, aún no detecto una emoción`,
)

// Arranca la captura y el análisis en cuanto el elemento <video> está montado
onMounted(iniciar)
</script>

<template>
  <main class="detector">
    <header class="detector__encabezado">
      <h1 class="marca">EmotionLens</h1>
      <button class="boton-volver" type="button" @click="emit('volver')">Cambiar nombre</button>
    </header>

    <section class="detector__camara">
      <MessageBox :texto="mensaje" />
      <div class="video-marco">
        <video ref="video" autoplay playsinline muted></video>
        <button v-if="error" class="boton boton--reintentar" type="button" @click="iniciar">
          Reintentar
        </button>
      </div>
      <MessageBox
        class="caja-mensaje--resultado"
        :class="{ 'caja-mensaje--activa': predominante }"
        :style="{ '--color': predominante?.color }"
        :texto="resultado"
      />
    </section>

    <section class="detector__emociones" aria-label="Porcentajes por emoción">
      <EmotionBar
        v-for="emocion in EMOCIONES"
        :key="emocion.id"
        :emocion="emocion"
        :porcentaje="porcentajes[emocion.id]"
        :destacada="predominante?.id === emocion.id"
      />
    </section>
  </main>
</template>
