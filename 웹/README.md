# Eye View

첫 방문 안저영상에서 시신경유두 주변 ROI를 입력받아 녹내장 시야 진행 점수를 계산하는 연구용 웹 데모입니다. 기존 환자 단위 교차검증에서 저장한 사례도 확인할 수 있습니다.

## 저장소 구성

| 파일 | 역할 |
| --- | --- |
| `eyeview_demo/index.html`, `style.css` | 화면 구조와 디자인 |
| `eyeview_demo/app.js` | 사례 선택, ROI 미리보기, 진행 점수 요청과 표시 |
| `eyeview_demo/serve_eyeview.py` | 같은 컴퓨터에서만 열리는 웹 서버와 사진 예측 API |
| `eyeview_demo/roi_inference.py` | 고정된 RETFound와 FLAIR 특징 추출, 저장된 로지스틱 회귀 모델로 점수 계산 |
| `eyeview_demo/build_data.py` | 로컬 GRaPE 실험 결과에서 검증 사례를 준비 |
| `eyeview_demo/build_single.py` | 기존 사례를 인터넷 없이 볼 수 있도록 HTML 한 파일로 묶기 |

## Windows에서 실행

기존 GRaPE 프로젝트와 그 프로젝트에 설치된 Python 3.11 환경을 사용합니다. 예측에는 RETFound 및 FLAIR 가중치와 GRaPE로 학습한 모델 파일이 필요합니다. 사례 화면에는 같은 프로젝트의 고정 분할과 교차검증 결과가 필요합니다. 이 자료는 각자 권한이 있는 로컬 경로에 보관합니다.

압축을 푼 폴더에서 PowerShell을 열고 아래 명령을 실행합니다. 프로젝트 위치가 다르면 첫 줄을 바꿉니다.

```powershell
$grapeProject = 'C:\Projects\GRAPE_Glaucoma'
$eyeViewPython = Join-Path $grapeProject '.venv311\Scripts\python.exe'
& $eyeViewPython -B .\eyeview_demo\build_data.py --project-root $grapeProject
& $eyeViewPython -B -u .\eyeview_demo\serve_eyeview.py --project-root $grapeProject --open-browser
```

브라우저에서 로컬 모델 연결 메시지가 나타나면, 시신경유두 주변으로 잘라낸 ROI를 선택하고 진행 점수를 계산합니다. 사진은 로컬 프로세스의 메모리에서 처리됩니다. 사례 화면만 필요하면 `build_data.py` 실행 뒤 `build_single.py`를 실행해 단일 HTML을 만들 수 있습니다.

## GitHub에 올릴 때

ZIP을 푼 뒤 `README.md`, `.gitignore`, `eyeview_demo/`가 저장소 최상위에 놓이도록 파일을 추가합니다. 환자 사진, 개별 예측 데이터, 원본 데이터와 모델 가중치는 로컬에 보관합니다. GitHub에 올리는 것은 소스 공유에 해당하며, 실시간 사진 예측을 시연할 때는 위 로컬 서버를 실행합니다.

## 자료

- [GRaPE 논문](https://doi.org/10.1038/s41597-023-02424-4)
- [RETFound 논문](https://doi.org/10.1038/s41586-023-06555-x)
- [FLAIR 공식 소스](https://github.com/jusiro/FLAIR)
