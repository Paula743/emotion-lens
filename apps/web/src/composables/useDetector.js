import { onBeforeUnmount, ref } from 'vue'
import { EMOCIONES } from '../data/emotions'
import { analizarCuadro, esSimulacion } from '../services/api'
import { normalizar } from '../utils/percentages'
import { useCamera } from './useCamera'

const IDS = EMOCIONES.map((e) => e.id)
const PAUSA_MS = 1000
const LIMITE_MS = 60000

const ERRORES_CAMARA = {
  NotAllowedError: 'No diste permiso para usar la cámara',
  NotFoundError: 'No se encontró ninguna cámara',
  NotReadableError: 'La cámara está siendo usada por otra aplicación',
}

const esperar = (ms) => new Promise((r) => setTimeout(r, ms))

export function useDetector(videoRef) {
  const camara = useCamera(videoRef)
  const mensaje = ref('Preparando...')
  const porcentajes = ref(normalizar({}, IDS))
  const error = ref(false)

  let sesion = 0
  let control = null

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

  // Envía un cuadro, espera la respuesta y repite: nunca hay peticiones encimadas.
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

  function detener() {
    sesion++
    control?.abort()
    camara.cerrar()
  }

  onBeforeUnmount(detener)

  return { mensaje, porcentajes, error, iniciar }
}
