# How a camera frame becomes a WhatsApp alert

Saving a recording and sending a notification are separate decisions. Follow the numbered diagrams in order. A camera can record useful evidence even when no message is sent.

## 1. System overview

```mermaid
flowchart TD
  DVR["Cameras and DVRs"] -->|RTSP| PI["Pi camera workers"]
  PI -->|Preview and controls| WEB["Local web console"]
  PI -->|Motion| RECORD["Motion recording"]
  PI -->|Motion samples| YOLO["Shared YOLO detector"]
  YOLO -->|Person or vehicle| OBJ["Object clip and evidence"]
  RECORD --> STORE["Diagnostic archive"]
  OBJ --> STORE
  STORE --> ADMIN["Archive admin and replay"]
  YOLO -->|Confirmed person| EVENT["Priority alert clip"]
  EVENT --> REVIEW["Cloud vision review"]
  REVIEW -->|Allowed| SEND["Recipient and cooldown checks"]
  SEND -->|Eligible| WA["Meta WhatsApp"]
  REVIEW -->|Suppressed| STOP["No message"]
  style STORE fill:#dbeafe,stroke:#47729d
  style WA fill:#ccf4df,stroke:#13765b
  style STOP fill:#ffe6de,stroke:#b4563e
```

The live detector runs on the Raspberry Pi. Cloud review sees selected frames from a completed alert video. The blue archive path stores evidence independently and never sends messages.

## 2. Raspberry Pi detection

```mermaid
flowchart TD
  CAM["Restore selected cameras"] --> DEC["Decode RTSP or encrypted Hikvision"]
  DEC --> BUF["Preview and pre-roll buffer"]
  BUF --> MOTION{"Motion after warmup<br/>and exclusions?"}
  MOTION -->|No| NEXT["Wait for another frame"]
  MOTION -->|Yes| SRC["Selected feed or fresh paired main frame"]
  SRC --> Q{"Interval and queue<br/>allow sample?"}
  Q -->|No| SKIP["Skip this sample"]
  Q -->|Yes| VIEW["Native view by default"]
  VIEW --> ARM["Arm YOLO26n 960 at 35 percent"]
  ARM --> SAVE["Analyzed frames and recent YOLO inputs"]
  ARM --> FILTER["Map boxes back and filter excluded centers"]
  FILTER -->|Person or vehicle| OBJ["Object recording if eligible"]
  FILTER -->|Person| TIME{"23:00 to 05:00 SAST?"}
  TIME -->|Yes| ALL["Whole view after exclusions"]
  TIME -->|No| AREA["Feet inside a priority area"]
  AREA --> PAIR{"Two nearby hits in<br/>successive samples<br/>within 8 seconds?"}
  ALL --> PAIR
  PAIR -->|Yes and armed| CLIP["Record confirmed alert clip"]
  PAIR -->|No| HOLD["No alert on this sample"]
  style CLIP fill:#ccf4df,stroke:#13765b
  style HOLD fill:#ffe6de,stroke:#b4563e
  style SAVE fill:#dbeafe,stroke:#47729d
```

The shared detector accepts at most one waiting frame per camera and enforces a 0.5-second minimum submission interval. One inference runs at a time. If the main feed is starting or reconnecting, the selected stream can supply the frame. NCNN is a startup fallback when Arm is unavailable. A person’s position is the bottom center of the box. Each occupied area rearms after a clear sample at least two seconds after its last person detection.

## 3. Cloud review and delivery

```mermaid
flowchart TD
  EVENT["Priority event and trigger frame"] --> DONE{"Clip saved and<br/>alerts enabled?"}
  DONE -->|Yes| OUT["Pi SQLite alert queue"]
  DONE -->|No| SKIP["No upload for delivery"]
  OUT --> VIDEO["FFmpeg prepares WhatsApp video"]
  VIDEO --> BLOB["Upload to Azure Blob Storage"]
  BLOB --> API["Notify API of completion"]
  API --> NEW{"New eligible alert clip?"}
  NEW -->|No| STOP["No new message"]
  NEW -->|Yes| MODEL["Review up to 10 chronological frames"]
  MODEL -->|Verdict and images| SQL["Assessment history in Azure SQL"]
  MODEL -->|Positive| USERS["Active recipients linked to device"]
  MODEL -->|Negative| STOP
  MODEL -->|Error| FALL{"Outage or<br/>overnight failure?"}
  FALL -->|Yes| USERS
  FALL -->|No| STOP
  USERS --> CHECK{"Recipient outside<br/>30-second cooldown?"}
  CHECK -->|Yes| META["Submit WhatsApp video template"]
  CHECK -->|No| THROTTLE["Skip and log throttling"]
  META --> LOG["Record provider result"]
  style SQL fill:#dbeafe,stroke:#47729d
  style META fill:#ccf4df,stroke:#13765b
  style STOP fill:#ffe6de,stroke:#b4563e
```

For a daytime priority alert the cloud model checks for a visible person. Overnight it checks for a person anywhere. A stored negative verdict suppresses delivery. A timeout or unavailable model allows normal recipient checks. Other assessment failures allow those checks only overnight. Retried completion can restore a missing assessment without sending a duplicate. Provider acceptance does not prove handset delivery.

## 4. Evidence, comparison and replay

```mermaid
flowchart TD
  MEDIA["Motion clips, object clips and evidence"] --> JOBS["Pi archive queue"]
  JOBS --> UP["Upload and verify size and checksum"]
  UP --> ARCH["Verified Azure archive and SQL metadata"]
  ARCH --> ADMIN["Admin review"]
  INPUT["Detector source frame"] --> PNG["Rolling 500 source PNGs and results"]
  INPUT --> RAM["Latest 8 Arm inputs in memory"]
  RAM --> INSPECT["Inspect actual model pixels"]
  PNG -->|Operator selects| CASE["Shared replay case"]
  ADMIN -->|Operator selects| CASE
  CASE --> LABEL["Review boxes or mark empty"]
  LABEL --> TEST["Compare models on labeled frames"]
  PNG -.->|Optional time-limited job| SHADOW["Motion zoom and mirror trial"]
  SHADOW --> REPORT["Local comparison report"]
  TEST --> SCORE["Matches, misses and extra predictions"]
  style ARCH fill:#dbeafe,stroke:#47729d
  style SHADOW fill:#fff0ce,stroke:#b27b16
  style REPORT fill:#fff0ce,stroke:#b27b16
```

The normal source frame and the model input serve different purposes. Open **Saved Media → Analyzed frames → YOLO input** to see a recent Arm input after contrast adjustment, resizing and padding. The PNG represents the normalized tensor in 8-bit color. **Zoom layout** shows an enabled motion profile before contrast enhancement. The optional shadow job reads saved frames, records comparisons locally and cannot send notifications or change the live alert policy. A still replay alone cannot test motion, queue timing or delivery.

## Where to look when a message is missing

| What you see | Next check |
|---|---|
| No motion recording | Stream health, warmup, motion sensitivity, exclusions, recording interval and free disk |
| Motion but no person | Detector queue, sampled frames, source resolution and YOLO input |
| Person box but no priority event | Capture time, foot position, consecutive matches and rearming |
| Priority event but no cloud assessment | Clip completion, alert setting, local outbox and upload status |
| Assessment but no message | Verdict, recipient assignment, throttling and provider status |

The main implementation files are `security_camera_core.py`, `object_detection.py`, `object_alerts.py`, `cloud_upload.py` and `archive_manager.py`. The API repository handles clip completion in `app.js`, visual assessment in `clip_assessments.js` and delivery rules in `notification_delivery_policy.js`.
