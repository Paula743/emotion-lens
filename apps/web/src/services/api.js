const USAR_SIMULACION = import.meta.env.VITE_USE_MOCK === 'true'
const API_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

export const esSimulacion = USAR_SIMULACION

// Datos inventados solo para probar la interfaz sin back.
function simular() {
  const azar = (max) => Math.random() * max
  return {
    face_detected: true,
    scores: {
      furia: azar(0.2),
      ansiedad: azar(0.2),
      alegria: azar(1),
      desagrado: azar(0.1),
      tristeza: azar(0.3),
      temor: azar(0.2),
      sorpresa: azar(0.2),
      // aburrimiento y verguenza se omiten: deben verse en 0%
    },
  }
}

export async function analizarCuadro(imagen, signal) {
  if (USAR_SIMULACION) {
    await new Promise((r) => setTimeout(r, 300))
    return simular()
  }

  const datos = new FormData()
  datos.append('frame', imagen, 'frame.jpg')

  const respuesta = await fetch(`${API_URL}/analyze`, {
    method: 'POST',
    body: datos,
    signal,
  })
  if (!respuesta.ok) throw new Error(`El servidor respondió ${respuesta.status}`)
  return respuesta.json()
}
