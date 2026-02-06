import { useState, useEffect } from 'react'
import reactLogo from './assets/react.svg'
import viteLogo from '/vite.svg'
import './App.css'
import UploadBox from './components/UploadBox'
import IntroSection from './components/IntroSection'


function App() {
  const [count, setCount] = useState(0)
  const [currentTime, setCurrentTime] = useState(0);
  useEffect(() => {
    fetch('/api/time').then(res => res.json()).then(data => {
      setCurrentTime(data.time);
    });
  }, []);
  return (
    <>
      <IntroSection/>
      {/* <div className='test'>
        <div>
          <a href="https://vite.dev" target="_blank">
            <img src={viteLogo} className="logo" alt="Vite logo" />
          </a>
          <a href="https://react.dev" target="_blank">
            <img src={reactLogo} className="logo react" alt="React logo" />
          </a>
        </div>
        <h1>Vite + React</h1>
        <div className="card">
          <button onClick={() => setCount((count) => count + 1)}>
            count is {count}
          </button>
          <p>The current time is {new Date(currentTime * 1000).toLocaleString()}.</p>
          <p>
            Edit <code>src/App.jsx</code> and save to test HMR
          </p>
        </div>
      
      <p className="read-the-docs" >
        Click on the Vite and React logos to learn more
      </p>
      </div> */}

      <h2 id="about">Upload image to see it's ripeness, shape and quality 🔍</h2>
      <ol>
        <li>Upload image from your device.</li>
        <li>Click Predict Image. </li>
        <li>Wait a second. </li>
        <li>Evaluate the result. </li>
      </ol>
      <UploadBox/>
    </>
  )
}

export default App
