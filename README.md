# RealSense Active Perception Navigation

ROS 2 Humble 的 RealSense-only 混合式導航框架（Global planning + RL local policy + safety）。

本專案已整理為「單一資料夾可帶走」版本。  
你只要上傳 / clone 這個資料夾即可，不再依賴外部 `DRL_robot_navigation_ros2` 模型路徑。

---

## 1. 專案目標

本系統提供兩種主模式：

1. **Map-based Goal Navigation（建議 Stretch3 實機先用）**
   - 使用 `map_server + AMCL` 做定位
   - Global path 走 A*
   - Local control 走 TD3 actor（可切 heuristic）
   - 所有控制都通過 `safety_filter`
   - 支援「initial pose 只給大概，AMCL 自動修正」

2. **Mapless Goal Navigation（RL 訓練 / 泛化）**
   - 不依賴預先地圖進行 local 決策
   - 可沿路累積掃描可視化 map（僅顯示/記錄）

3. **Isaac Sim 4.5 RealSense-only Navigation Simulation**
   - 新增 package：`isaac_realsense_sim`
   - Isaac Sim 只負責 world、robot、RealSense-like RGB-D camera、ROS2 bridge、`/odom`、`/tf`、`/cmd_vel` 控制與 RViz 可視化
   - 導航決策仍由本 repo 既有 `rl_local_planner` / `realsense_observation` / `safety_filter` 負責
   - 不啟動 Nav2，不依賴 `carter_navigation`

---

## 2. 已內嵌資源（可直接帶到 Stretch3）

### TD3 模型（已放進專案）

- `src/rl_local_planner/models/td3_velodyne_actor.pth`
- `src/rl_local_planner/models/rtd3_velodyne_candidate_20260506_201446_t332765_sr0.80.tar.gz` (LSTM / RTD3)

`drl_goal_planner_node` 會用 config 指定的相對路徑（目前預設為上面的 `rtd3...tar.gz`），並在 install 後從 `share/rl_local_planner/models/` 讀取，不再需要外部絕對路徑。

---

## 3. 主要套件與功能

- `realsense_observation`
  - RealSense depth -> sector observation
  - 發布 `/rl_observation`、debug image/markers

- `active_perception`
  - 左右掃視（pan joint 或 base 微旋轉）
  - 發布 `/head_swing_state`、`/scan_cmd_vel`

- `frontier_global_planner`
  - Frontier 偵測/聚類/打分
  - 發布 `/frontier_goal` 與 RViz markers

- `rl_local_planner`
  - `drl_goal_planner_node`（A* global + TD3 local）
  - `drl_mapless_goal_planner_node`（mapless local）
  - `rl_local_planner_node`（heuristic/RL 介面）
  - 訓練/評估 script

- `recovery_manager`
  - stuck 檢測與恢復狀態機

- `safety_filter`
  - 最終速度仲裁 + 近障安全限制
  - 輸出唯一控制 `/cmd_vel`（或 Stretch3 remap topic）

- `hybrid_rl_exploration_bringup`
  - launch / config / rviz / worlds / model

- `isaac_realsense_sim`
  - Isaac Sim 4.5 standalone bringup
  - RealSense-like RGB/depth/camera_info/PointCloud2 topics
  - depth image -> `/depth_scan`
  - pointcloud filter, goal publisher, TF/debug/RViz integration
  - one-command launch: `ros2 launch isaac_realsense_sim full_system.launch.py`

---

## Isaac Sim 4.5 快速啟動

```bash
cd /home/david/Desktop/laiting/rl_base_navigation/isaac_sim_for_navigation/RealSense-Active-Perception-Navigation
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch isaac_realsense_sim full_system.launch.py
```

可選：

```bash
ros2 launch isaac_realsense_sim full_system.launch.py world_usd:=fallback
ros2 launch isaac_realsense_sim full_system.launch.py world_usd:=/Isaac/Environments/Hospital/hospital.usd
ros2 launch isaac_realsense_sim full_system.launch.py planner_type:=mapless
ros2 run isaac_realsense_sim goal_publisher --x 3.0 --y 2.0 --yaw 0.0
```

Isaac Sim 模式預設載入 `world_usd:=fallback` 產生的 hospital-like navigation world。這個 world 和 `isaac_hospital_map.pgm` 由同一份 `hospital_layout.py` 幾何生成，所以 RViz 的 `/map` 會和 Isaac 內的牆、病床、櫃子、走廊對齊。牆面已改成藍綠色醫院牆與深色踢腳板，地板有格線，RGB 影像會比白牆更容易辨識。RViz 的 `2D Goal Pose` 會發布到 `/goal_pose`，並顯示 `/map`、`/global_plan`、RGB、depth preview、LaserScan 與 TF。

預設 world 也加入 RoboPoint/VLM 測試物件：藍色沙發、圓桌、橘色三角錐、黃色警示牌、綠色盆栽。這些物件的 footprint 也會寫入 PGM，避免相機看得到但導航地圖不存在。

RoboPoint bridge 可把自然語言指令轉成 `/goal_pose`：

```bash
ros2 launch isaac_realsense_sim full_system.launch.py enable_robopoint_bridge:=true
ros2 topic pub --once /user_instruction std_msgs/msg/String "{data: '走到三角錐前'}"
```

如果要 GUI 文字對話框與 RGB 預覽，使用：

```bash
ros2 launch isaac_realsense_sim full_system.launch.py enable_robopoint_bridge:=true enable_robopoint_gui:=true
```

GUI 會顯示 `/camera/color/image_raw`，輸入文字會發布 `/user_instruction`，並用紅圈/黃十字標示 RoboPoint 選到的 `/robopoint/selected_pixel`。

如果目前 RGB 畫面沒有要求的物件，bridge 會在 GUI 對話框與 `/robopoint/response` 回覆找不到，清除舊的標點，並且不發布 `/goal_pose`，避免機器人亂走。

bridge 現在也支援 RoboPoint 論文中的 free-space / surface affordance 測試，不只是幾個特定物件。可以輸入：

```text
走到牆邊
走到左邊牆角
去走廊前方
走到空地
你能看到何物
```

目前預設 `use_mock_robopoint:=true`，先驗證 RGB-D / depth / TF / goal pipeline；真正 RoboPoint inference 的接點在 `isaac_realsense_sim/robopoint_goal_bridge_node.py::get_robopoint_pixel`。

`isaac_realsense_sim` 內建與預設 generated hospital world 對齊的靜態 PGM/YAML 地圖：

- `src/isaac_realsense_sim/maps/isaac_hospital_map.pgm`
- `src/isaac_realsense_sim/maps/isaac_hospital_map.yaml`

啟動時會由 `static_map_publisher` 發布到 `/map` 和 `/map_display`，不使用 Nav2 `map_server`。

詳細使用方式、topic contract、Isaac asset 搜尋與 troubleshooting 請看：

- `src/isaac_realsense_sim/README.md`
- `src/isaac_realsense_sim/docs/isaac_sim_integration_notes.md`
- `src/isaac_realsense_sim/docs/available_isaac_assets.md`
- `src/isaac_realsense_sim/docs/topic_interface.md`

---

## 4. 這次新增的 Stretch3 部署能力

### 新增 launch

- `bringup_stretch3_goal_navigation.launch.py`
  - RealSense depth -> `/depth_scan`
  - 啟動 `nav2_map_server + nav2_amcl + lifecycle_manager`
  - 啟動 `drl_goal_planner_node`（topic map source + AMCL pose correction）
  - 啟動 `safety_filter_node`
  - 可直接 RViz 點 `2D Goal Pose`

- `bringup_stretch3_mapless_navigation.launch.py`
  - 不依賴預先地圖，直接 mapless goal navigation

### 新增 config

- `config/amcl_realsense.yaml`
- `config/drl_goal_planner_stretch3.yaml`

### `drl_goal_planner_node` 強化

1. **支援 topic map 規劃來源**
   - `planning_map_source: topic`
   - `planning_map_topic: /map`
   - 可直接使用 `map_server` / SLAM 產生的 OccupancyGrid 做 A*

2. **支援 AMCL pose 校正**
   - `use_localization_pose: true`
   - 訂閱 `/amcl_pose`
   - initial pose 有誤差時，透過 AMCL 收斂修正後，planner 用修正後位置導航

3. **TD3 模型路徑可攜**
   - 相對路徑 + package share 解析

4. **狀態可觀測**
   - `/td3_status` 現在包含 `pose_source=amcl|odom|none`

---

## 5. 安裝與建置（本機 / Stretch3）

> 注意：工作路徑含空白，指令要加引號。

```bash
cd "/home/laiting/Desktop/NTHU_HRC_lab/navigation_rl/RealSense Active Perception Navigation"
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

---

## 6. 部署前完整性檢查

```bash
cd "/home/laiting/Desktop/NTHU_HRC_lab/navigation_rl/RealSense Active Perception Navigation"
./scripts/verify_deploy_bundle.sh
```

你應該看到：
- TD3 model 檔案存在
- Stretch3 launch 檔存在
- AMCL / stretch3 config 存在

---

## 7. Stretch3 實機部署流程（Map-based，含 initial pose 修正）

### 7.1 前置條件

1. Stretch3 底盤/驅動節點已啟動，能提供：
   - odom topic（例如 `/stretch/odom`）
   - 底盤速度輸入 topic（例如 `/stretch/cmd_vel`）
2. RealSense ROS2 driver 已啟動，且有 depth + camera_info topic
3. 已有 2D 地圖 YAML（`map.yaml` + 對應 pgm/png）

### 7.2 啟動導航

```bash
cd "/home/laiting/Desktop/NTHU_HRC_lab/navigation_rl/RealSense Active Perception Navigation"
source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 launch hybrid_rl_exploration_bringup bringup_stretch3_goal_navigation.launch.py \
  map_yaml:=/absolute/path/to/your_map.yaml \
  odom_topic:=/stretch/odom \
  cmd_vel_topic:=/stretch/cmd_vel \
  depth_topic:=/camera/camera/depth/image_rect_raw \
  camera_info_topic:=/camera/camera/depth/camera_info \
  depth_output_frame:=base_link \
  scan_topic:=/depth_scan \
  goal_topic:=/goal_pose
```

### 7.3 給 initial pose（可有誤差）

在 RViz 用 `2D Pose Estimate` 給大概位置與朝向（不用非常準）。  
AMCL 會用 `/depth_scan` + map 自動收斂修正，之後 `drl_goal_planner_node` 使用 `/amcl_pose` 進行規劃。

### 7.4 下 goal

在 RViz 用 `2D Goal Pose`。

---

## 8. 關鍵驗證指令（實機必跑）

### 8.1 確認 TD3 模型真的載入

看啟動 log 應出現：

- `Loaded TD3 actor: .../td3_velodyne_actor.pth`
- `local_mode=td3_torch`

### 8.2 確認 TD3 狀態與姿態來源

```bash
ros2 topic echo /td3_status --once
```

預期：
- `td3_loaded=True`
- `pose_source=amcl`（localization 收斂後）

### 8.3 確認 local planner / global planner 都有輸出

```bash
ros2 topic echo /global_plan --once
ros2 topic echo /td3_local_path --once
```

### 8.4 確認安全層為唯一最終輸出

```bash
ros2 topic echo /rl_cmd_vel --once
ros2 topic echo /cmd_vel --once
ros2 topic echo /safety_filter_state --once
```

---

## 9. Mapless 模式（不使用預設地圖）

```bash
ros2 launch hybrid_rl_exploration_bringup bringup_stretch3_mapless_navigation.launch.py \
  odom_topic:=/stretch/odom \
  cmd_vel_topic:=/stretch/cmd_vel \
  depth_topic:=/camera/camera/depth/image_rect_raw \
  camera_info_topic:=/camera/camera/depth/camera_info \
  depth_output_frame:=base_link \
  scan_topic:=/depth_scan
```

這個模式可做泛化與決策訓練，不需要預載 map。

---

## 10. RL 訓練與評估

### 訓練（目前以環境流程與介面為主）

```bash
ros2 run rl_local_planner train_rl_policy --dry-run
```

或：

```bash
ros2 launch hybrid_rl_exploration_bringup train_rl_exploration.launch.py dry_run:=true
```

---

## 11. TD3 滑鼠追隨測試（不使用 A*）

新增 launch：

- `follow_td3_mouse_goal.launch.py`

用途：

- Global planner 關閉（`use_global_planner=false`）
- local planner 僅使用 TD3 actor
- 目標由 RViz 滑鼠互動控制（Interactive Marker / Publish Point / 2D Goal Pose）
- 跟隨目標 topic 與一般導航分離：`/td3_follow_goal`
- 啟動前自動清理舊 Gazebo/導航程序（`clean_start=true` 預設）
- 自動選擇可用 `GAZEBO_MASTER_URI`，避免舊 `gzserver` port 衝突

啟動：

```bash
ros2 launch hybrid_rl_exploration_bringup follow_td3_mouse_goal.launch.py
```

操作：

1. RViz 左側保持 `Mouse Goal Marker` 顯示為啟用（topic: `/mouse_goal/update`）。
2. 用上方 `Interact` 工具直接拖曳紅色目標標記（TD3 Goal）。
3. 或用 `Publish Point` 工具點擊地面（`/clicked_point`）更新目標。
4. 或用 `2D Goal Pose`（此 launch 已改成發佈到 `/td3_follow_goal`）。
5. 機器人會持續追隨移動中的目標（goal pose 連續更新）。

### 評估

```bash
ros2 run rl_local_planner evaluate_policy --episodes 10 --output-dir runs/realsense_exploration_eval
```

輸出：
- `evaluation_metrics.csv`
- `evaluation_metrics.json`

---

## 11. 參數與調校重點

### `drl_goal_planner_stretch3.yaml`

- `use_localization_pose`: `true`（初始位姿誤差修正核心）
- `planning_map_source`: `topic`
- `planning_map_topic`: `/map`
- `map_frame`: `map`
- `td3_actor_path`: `models/td3_velodyne_actor.pth`

### `safety_filter.yaml`

- `hard_stop_distance`
- `stop_distance`
- `warning_distance`
- `side_warning_distance`

若實機太保守/太常停，可小幅調低 `warning_distance`。  
若仍有撞牆風險，先調高 `hard_stop_distance` 與 `stop_distance`。

---

## 12. 常見問題

### Q1. 只會轉、不前進

先看：
```bash
ros2 topic echo /td3_status --once
ros2 topic echo /safety_filter_state --once
```
若 `safety_filter_state` 長期 `emergency_turn` / `stop_front`，代表前方深度太近或 scan frame/TF 有誤。

再確認目標是否有進來（follow 模式）：
```bash
ros2 topic echo /td3_follow_goal --once
ros2 topic echo /cmd_vel
```

### Q0. RViz 顯示 `No Image` / 沒地圖 / 不會動

通常是舊 Gazebo 殘留或 spawn 沒成功。先看：
```bash
ros2 topic list | rg -E '/camera/image_raw|/camera/depth/image_rect_raw|/depth_scan|/odom|/map'
```

再重啟 follow launch（預設已自動清理）：
```bash
ros2 launch hybrid_rl_exploration_bringup follow_td3_mouse_goal.launch.py clean_start:=true
```

### Q2. TD3 路線沒顯示

確認 RViz 有勾 `TD3 Local Path`（topic `/td3_local_path`），並檢查：
```bash
ros2 topic hz /td3_local_path
```

### Q3. initial pose 給了還是飄

檢查：
- `/amcl_pose` 是否有更新
- `map -> odom -> base_link` TF 是否連通
- depth scan frame 是否與 TF 一致（`depth_output_frame`）

---

## 13. 建議 GitHub 上傳內容

你可以直接上傳整個資料夾。  
若要減小 repo 體積，建議不要上傳 `build/`, `install/`, `log/`（可重建）。

必要保留：
- `src/`
- `scripts/verify_deploy_bundle.sh`
- `README.md`

---

## 14. 一鍵重點指令

```bash
# build
colcon build --symlink-install

# source
source install/setup.bash

# Stretch3 + 地圖 + AMCL + TD3 local
ros2 launch hybrid_rl_exploration_bringup bringup_stretch3_goal_navigation.launch.py map_yaml:=/abs/path/map.yaml

# topic check
ros2 topic list
ros2 topic echo /rl_observation --once
ros2 topic echo /td3_status --once
ros2 topic echo /cmd_vel --once
```
