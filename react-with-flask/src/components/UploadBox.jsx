import React, { useState } from 'react';
import '../style/spinner.css'

function UploadBox() {
  const [model, setModel] = useState('YOLOv11')   // store the model using
  const [image, setImage] = useState(null); //image type = File
  const [preview, setPreview] = useState(null);  //preview type = URL
  const [predict, setPredict] = useState(null); //predict type = output.jpg ; show when status=success
  const [loading, setLoading] = useState(false); //for loading after fetching image and waiting for response

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    setImage(file);
    document.getElementById("b2").removeAttribute('disabled')
    setPreview(URL.createObjectURL(file)); // show preview
    setPredict(null);
  };

    //the input file is hidden by default, being clicked on click the button
  const openFileExplorer = () => {
    document.getElementById('fileInput').click();
  };

  const handleFileSend = async () => {
    if (!image) return;
    setPredict(null);

    setLoading(true)
    const formData = new FormData();
    formData.append("image", image); // "image" must match Flask's key
    formData.append("model", model);
  
    try {
      const res = await fetch("/api/detect", {
        method: "POST",
        // no need header because FormData handle it
        body: formData,
      });

      //if flask return an error like html
      if (!res.ok) {
        const errorText = await res.text(); // might be HTML
        console.error("Server error:", errorText);
        return;
      }
  
      const data = await res.json();
      console.log(data); // Print the response (json) from Flask to console log
      console.log(data['status'])
      if (data['status'] === 'success' ){
        console.log("done")
        const imageURL = "http://localhost:5000" + data.url +"?t=${Date.now()}"
        setPredict(imageURL)
      }
    } catch (err) {
      console.error("Upload failed", err);
    }
    finally{
      setLoading(false)
    }
  };
  

  return (
    <div>
      <div className="dropdown" style ={{marginBottom:'50px'}}>
        <button className="btn btn-secondary dropdown-toggle" type="button" data-bs-toggle="dropdown" aria-expanded="false">
          {model}
        </button>
        <ul className="dropdown-menu" type = ''>
          <li><button className="dropdown-item" type="button" onClick={() => setModel('YOLOv11')}>YOLOv11</button></li>
          <li><button className="dropdown-item" type="button" onClick={() => setModel('MyModel')}>My model</button></li>
        </ul>
      </div>

      <input
        type="file"
        accept="image/*"
        id="fileInput"
        style={{ display: 'none' }}
        onChange={handleFileChange}
      />

      <button onClick={openFileExplorer}>📂 Choose Image</button>
      <button id="b2" onClick={handleFileSend} disabled={!image}>🤖 Predict Image</button>

      <div style = {{display:'flex', textAlign:'center', justifyContent:'center'}}>
        {preview && (
          <div style={{ margin: '10px' }}>
            <p>Preview:</p>
            <img src={preview} alt="Preview" style={{ maxWidth: '400px', margin:'auto' }} />
          </div>
        )}

        {predict && (
          <div style={{ margin: '10px '}}>
            <p>Predict:</p>
            <img src={predict} alt="predict" style={{ maxWidth: '400px', margin:'auto'}}/>
          </div>
        )}

        {loading && (
          <div className="overlay">
            <div className="spinner"></div>
          </div>
        )}

      </div>
      <div id="nothing">

      </div>
    </div>
  );
}

export default UploadBox;
