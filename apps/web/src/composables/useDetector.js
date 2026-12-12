/**
 * Composable que coordina la cámara y el ciclo periódico de inferencia emocional.
 */
import { onBeforeUnmount, ref } from 'vue'
import { EMOCIONES } from '../data/emotions'
import { analizarCuadro, esSimulacion } from '../services/api'
import { normalizar } from '../utils/percentages'
import { useCamera } from './useCamera'

const IDS = EMOCIONES.map((e) => e.id)
const PAUSA_MS = 1000   // Intervalo entre el fin de una respuesta y el siguiente envío
const LIMITE_MS = 60000 // Tiempo máximo de espera por petición antes de abortarla

// Mensajes amigables para los errores más comunes de MediaDevices.getUserMedia
const ERRORES_CAMARA = {
  NotAllowedError: 'No diste permiso para usar la cámara',
  NotFoundError: 'No se encontró ninguna cámara',
  NotReadableError: 'La cámara está siendo usada por otra aplicación',
}

const esperar = (ms) => new Promise((r) => setTimeout(r, ms))

/**
 * Administra el ciclo de detección de emociones sobre un elemento <video>.
 *
 * @param {import('vue').Ref<HTMLVideoElement | null>} videoRef - Referencia al video de la vista.
 * @returns {{ mensaje: import('vue').Ref<string>, porcentajes: import('vue').Ref<Record<string, number>>, error: import('vue').Ref<boolean>, iniciar: () => Promise<void> }}
 */
export function useDetector(videoRef) {
  const camara = useCamera(videoRef)
  const mensaje = ref('Preparando...')
  const porcentajes = ref(normalizar({}, IDS))
  const error = ref(false)

  let sesion = 0 // Contador para ignorar respuestas de sesiones ya detenidas
  let control = null

  /** Abre la cámara e inicia el ciclo de análisis; permite reintentar tras un error. */
  async function iniciar() {
    detener()
    const miSesion = sesion
    error.value = false
    mensaje.value = 'Abriendo cámara...'

    try {
      await camara.abrir()
    } catch (e) {
      if (miSesion !== sesion) return
      error.value = true
      mensaje.value = ERRORES_CAMARA[e.name] ?? e.message
      return
    }
    if (miSesion !== sesion) return
    mensaje.value = 'Detectando rostro...'
    ciclo(miSesion)
  }

  /** Envía un cuadro, espera la respuesta y repite: nunca hay peticiones encimadas. */
  async function ciclo(miSesion) {
    while (miSesion === sesion) {
      control = new AbortController()
      const limite = setTimeout(() => control.abort(), LIMITE_MS)
      try {
        const imagen = await camara.capturar()
        if (imagen) {
          const datos = await analizarCuadro(imagen, control.signal)
          if (miSesion !== sesion) return
          if (datos.face_detected) {
            porcentajes.value = normalizar(datos.scores, IDS)
            mensaje.value = esSimulacion
              ? 'Leyendo emoción... (modo simulado)'
              : 'Rostro detectado, leyendo emoción...'
          } else {
            porcentajes.value = normalizar({}, IDS)
            mensaje.value = 'No detecto un rostro, colócate frente a la cámara'
          }
        }
      } catch {
        if (miSesion !== sesion) return
        porcentajes.value = normalizar({}, IDS)
        mensaje.value = 'Sin respuesta del servidor, reintentando...'
      } finally {
        clearTimeout(limite)
      }
      await esperar(PAUSA_MS)
    }
  }

  /** Cancela la petición activa, invalida la sesión actual y libera la cámara. */
  function detener() {
    sesion++
    control?.abort()
    camara.cerrar()
  }

  onBeforeUnmount(detener)

  return { mensaje, porcentajes, error, iniciar }
}
