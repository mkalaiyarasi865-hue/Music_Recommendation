const video = document.getElementById("video");
const captureButton = document.getElementById("capture");
const emotionText = document.getElementById("emotion");
const musicContainer = document.getElementById("music-container");

// Access webcam
navigator.mediaDevices.getUserMedia({ video: true })
    .then(stream => {
        video.srcObject = stream;
    })
    .catch(error => console.error("Error accessing webcam:", error));

// Capture image and send to backend
captureButton.addEventListener("click", () => {
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(blob => {
        const formData = new FormData();
        formData.append("image", blob, "image.jpg");

        fetch("http://127.0.0.1:5000/predict", {
            method: "POST",
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            emotionText.textContent = `Detected Emotion: ${data.emotion}`;
            musicContainer.innerHTML = "";

            if (data.songs.length === 0) {
                musicContainer.innerHTML = "<p>No songs available for this emotion.</p>";
                return;
            }

            data.songs.forEach(song => {
                const audioWrapper = document.createElement("div");
                audioWrapper.classList.add("audio-item");

                const audio = document.createElement("audio");
                audio.controls = true;

                // Extract filename from the path
                const filename = song.split("/").pop();

                // Use Flask route to serve the music
                audio.src = `http://127.0.0.1:5000/music/${data.emotion}/${filename}`;

                audioWrapper.appendChild(audio);
                musicContainer.appendChild(audioWrapper);
            });
        })
        .catch(error => console.error("Error fetching songs:", error));
    }, "image/jpeg");
});
