export function getContainedVideoRect(boxWidth, boxHeight, videoWidth, videoHeight) {
  if (!boxWidth || !boxHeight || !videoWidth || !videoHeight) return null;

  const scale = Math.min(boxWidth / videoWidth, boxHeight / videoHeight);
  const width = videoWidth * scale;
  const height = videoHeight * scale;
  return {
    left: (boxWidth - width) / 2,
    top: (boxHeight - height) / 2,
    width,
    height,
  };
}
