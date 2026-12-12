/**
 * Composable para gestionar el acceso a la cámara web y la captura de cuadros.
 *
 * @param {import('vue').Ref<HTMLVideoElement | null>} videoRef - Referencia al elemento <video>.
 * @returns {{ abrir: () => Promise<void>, capturar: () => Promise<Blob | null>, cerrar: () => void }}
 */
export function useCamera(videoRef) {
  let flujo = null
  let turno = 0 // Identifica cada apertura para descartar permisos resueltos tras cerrar
  const lienzo = document.createElement('canvas')

  /** Solicita acceso a la cámara frontal y reproduce el flujo en el elemento <video>. */
  async function abrir() {
    cerrar()
    const miTurno = turno
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Este navegador no permite usar la cámara (se requiere HTTPS o localhost)')
    }
    const nuevo = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
      audio: false,
    })
    // Si se cerró la vista mientras se pedía el permiso, se apaga la cámara.
    if (miTurno !== turno || !videoRef.value) {
      nuevo.getTracks().forEach((t) => t.stop())
      return
    }
    flujo = nuevo
    videoRef.value.srcObject = flujo
    await videoRef.value.play()
  }

  /** Toma el cuadro actual del video y lo codifica como Blob JPEG (calidad 0.8). */
  function capturar() {
    const video = videoRef.value
    if (!video?.videoWidth) return Promise.resolve(null)
    lienzo.width = video.videoWidth
    lienzo.height = video.videoHeight
    lienzo.getContext('2d').drawImage(video, 0, 0)
    return new Promise((resolve) => lienzo.toBlob(resolve, 'image/jpeg', 0.8))
  }

  /** Detiene todas las pistas de video activas e invalida aperturas pendientes. */
  function cerrar() {
    turno++
    flujo?.getTracks().forEach((t) => t.stop())
    flujo = null
  }

  return { abrir, capturar, cerrar }
}
