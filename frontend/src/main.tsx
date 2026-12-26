import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import { EngineStatus } from './components/EngineStatus'
import { applyTheme } from './state/theme'
import './styles.css'
import './objects.css'

applyTheme()
createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
    <EngineStatus />
  </StrictMode>,
)
