const video = document.querySelector("video"), statusLine = document.querySelector("output");
const start = document.querySelector("#start"), stop = document.querySelector("#stop");
let active = false;
stop.onclick = () => {
  active = false;
  stop.disabled = true;
  video.srcObject?.getTracks().forEach(track => track.stop());
};
window.addEventListener("pagehide", () => stop.onclick());
start.onclick = async () => {
  start.disabled = true;
  active = true;
  statusLine.value = "Starting camera...";
  let mesh, stream;
  try {
    mesh = new FaceMesh({locateFile: file => "https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619/" + file});
    mesh.setOptions({maxNumFaces: 1});
    const observe = closureMonitor();
    mesh.onResults(results => {
      const face = results.multiFaceLandmarks?.[0];
      let ratio = NaN;
      if (face) {
        const ear = indices => eyeRatio(face, indices, video.videoWidth, video.videoHeight);
        ratio = (ear([33,160,158,133,153,144]) + ear([362,385,387,263,373,380])) / 2;
      }
      statusLine.value = observe(ratio, performance.now());
    });
    stream = await navigator.mediaDevices.getUserMedia({video: {facingMode: "user"}, audio: false});
    video.srcObject = stream;
    await video.play();
    stop.disabled = false;
    while (active && stream.active) {
      await mesh.send({image: video});
      await new Promise(requestAnimationFrame);
    }
    statusLine.value = "Camera stopped";
  } catch (error) {
    statusLine.value = active ? "Monitor unavailable: " + error.message : "Camera stopped";
  } finally {
    active = false;
    stream?.getTracks().forEach(track => track.stop());
    video.srcObject = null;
    try { await mesh?.close(); } finally { start.disabled = false; stop.disabled = true; }
  }
};
