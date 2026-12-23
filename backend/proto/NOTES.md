# A2F-3D NIM integration notes (banked for next turn)

## Container
- Image: nvcr.io/nim/nvidia/audio2face-3d:1.3
- Quick-start compose: NVIDIA/Audio2Face-3D-Samples quick-start/docker-compose.yml
  - TWO services: (1) one-shot TRT model gen: ./service/generate_trt_models.py --stylization-config ... --advanced-config ...
    (2) main: entrypoint a2f_pipeline.run --stylization-config ... --deployment-config ... --advanced-config ...
  - env NGC_API_KEY; NIM_DISABLE_MODEL_DOWNLOAD: true; mounts ./configs (from quick-start/configs) + a2f-3d-init-data
  - NO ports: line found in compose -> port still TBC (check quick-start/README.md or client config)
- Client example in samples repo: scripts/audio2face_3d_api_client/a2f_3d/client/ (auth.py etc.)

## gRPC schema (vendored in backend/proto/, Apache-2.0)
- package nvidia_ace.services.a2f.v1, service A2FService:
    rpc PushAudioStream(stream nvidia_ace.a2f.v1.AudioStream) returns ???  <- RETURN TYPE NOT YET CAPTURED
- nvidia_ace.a2f.v1.proto:
    message AudioStream { oneof stream_part { ... header/audio ... } }
    message AudioStreamHeader {...}
    message FloatArray { repeated float values = 1; }
    message FaceParameters {...}  message BlendShapeParameters { map<string,float> bs_weight_multipliers=1; bs_weight_offsets=2; enable_clamping_bs_weight=3; }
    message AudioWithEmotion { bytes audio_buffer=1; repeated EmotionWithTimeCode emotions=2; }
  -> response message (with blendshape weights + timecode) still to identify: grep a2f.v1.proto for the response
     type of PushAudioStream, likely has repeated blendshape weights w/ timestamps.
- Vendored: nvidia_ace.services.a2f.v1.proto, nvidia_ace.a2f.v1.proto, nvidia_ace.audio.v1.proto
  (nvidia_ace.services.a2f_controller.proto came back EMPTY - wrong filename; real one is
   nvidia_ace.services.a2f_controller.v1.proto per tree listing; delete/re-fetch if needed)
- Other protos available upstream if imports demand: status.v1, emotion_with_timecode.v1, controller.v1, etc.
  (proto/protobuf_files/ in samples repo)

## Wiring already done (this session)
- backend/app/facesource/a2f_nim.py: A2FNimSource skeleton (PCM extract, name norm, lazy stub; raises
  FaceSourceUnavailable until transport implemented)
- config.py: A2F_NIM_URL, A2F_NIM_PROTO (default proto/a2f3d.proto -> NOTE: vendored files are
  backend/proto/nvidia_ace.*.proto; set A2F_NIM_PROTO=proto/ or point at a compiled _pb2 module)
- facesource/__init__.py: NIM branch before bridge branch; compose passes both env vars
- scripts/a2f-service.conf.example: Option A documents FACE_SOURCE=a2f A2F_NIM_URL=grpc://localhost:<PORT>

## Next steps (in order)
1. grep services.a2f.v1.proto line 29-32 fully for PushAudioStream return type; grep a2f.v1.proto for that
   message's blendshape fields (names + timestamps). Read samples client (a2f_3d/client/) for call pattern.
2. Find serving port (quick-start/README.md or client default endpoint).
3. Implement A2FNimSource transport: grpc channel, stream AudioStream (header w/ sample rate, then pcm chunks),
   collect responses -> FaceFrame list at settings.face_fps; map blendshape names via _norm().
4. Vendor quick-start/configs/*.yaml + init-data into repo (or volume-mount) for the compose swap.
5. Fill real tag/port into scripts/a2f-service.conf.example; user runs gpu-to-a2f.sh then
   FACE_SOURCE=a2f A2F_NIM_URL=... docker compose up -d backend.


## STATUS: transport IMPLEMENTED (this session)
- PushAudioStream returns Status only; the frame channel is
  A2FControllerService.ProcessAudioStream(stream AudioStream) -> stream AnimationDataStream.
- Request: AudioStreamHeader{audio_header=AudioHeader{PCM, mono, sr, 16}} -> AudioWithEmotion
  {audio_buffer} chunks -> EndOfAudio.
- Response: header.skel_animation_header.blend_shapes (names, positional, once) +
  AnimationData.skel_animation.blend_shape_weights = FloatArrayWithTimeCode{time_code, values}.
- a2f_nim.py: full streaming client, resamples rows onto face_fps, dense weights aligned
  to ARKIT_SHAPES; py_compile clean.
- Compiled protos: NOT compiled by us; using upstream wheel proto/wheels/nvidia_ace-1.2.0
  (30 _pb2 modules). requirements.txt now has grpcio + the wheel -> backend image
  needs a rebuild (docker compose build backend) before the NIM path can import.
- OPEN: serving port unknown (upstream compose publishes none); wheel is 1.2.0 vs image
  1.3 - if schema drifts, recompile from vendored protos with upstream
  proto/generate_code_from_protos.py inside the backend container.
