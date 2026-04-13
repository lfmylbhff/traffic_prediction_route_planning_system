"""
API服务模块
功能：提供RESTful API接口用于交通流量预测
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import json
import os
import sys
import hashlib
import jwt
from datetime import datetime, timedelta
from functools import wraps
from itertools import combinations

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.prediction.predictor import TrafficFlowPredictor
from src.route_planner.route_planner import haversine_distance_m, dijkstra_shortest_path

app = Flask(__name__, static_folder='../static', static_url_path='')
CORS(app)

# 初始化预测器
predictor = TrafficFlowPredictor()

# 获取项目根目录
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 加载模型（如果存在）
model_dir = os.path.join(base_dir, 'data', 'models')
rnn_model_path = os.path.join(model_dir, 'rnn_model.pth')
lstm_model_path = os.path.join(model_dir, 'lstm_model.pth')
normalize_params_path = os.path.join(model_dir, 'normalize_params.json')

print(f"模型目录: {model_dir}")
print(f"LSTM模型路径: {lstm_model_path}")
print(f"LSTM模型存在: {os.path.exists(lstm_model_path)}")
print(f"RNN模型路径: {rnn_model_path}")
print(f"RNN模型存在: {os.path.exists(rnn_model_path)}")

if os.path.exists(lstm_model_path):
    predictor.load_model('lstm', lstm_model_path)
    print("LSTM模型加载成功")
else:
    print("警告: LSTM模型文件不存在")

if os.path.exists(rnn_model_path):
    predictor.load_model('rnn', rnn_model_path)
    print("RNN模型加载成功")
else:
    print("警告: RNN模型文件不存在")

if os.path.exists(normalize_params_path):
    with open(normalize_params_path, 'r', encoding='utf-8') as f:
        params = json.load(f)
        predictor.set_normalize_params(params)
    print("归一化参数加载成功")
else:
    print("警告: 归一化参数文件不存在")

# JWT密钥（生产环境应使用环境变量）
JWT_SECRET = 'traffic_flow_prediction_secret_key_2026'
JWT_ALGORITHM = 'HS256'

# 用户数据文件（简单实现，生产环境应使用数据库）
USERS_FILE = os.path.join(base_dir, 'data', 'users.json')

# 初始化用户数据文件
os.makedirs(os.path.dirname(USERS_FILE), exist_ok=True)
if not os.path.exists(USERS_FILE):
    with open(USERS_FILE, 'w', encoding='utf-8') as f:
        json.dump({}, f, ensure_ascii=False, indent=2)

def load_users():
    """加载用户数据"""
    try:
        with open(USERS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return {}

def save_users(users):
    """保存用户数据"""
    with open(USERS_FILE, 'w', encoding='utf-8') as f:
        json.dump(users, f, ensure_ascii=False, indent=2)

def hash_password(password):
    """密码哈希"""
    return hashlib.sha256(password.encode()).hexdigest()

def generate_token(username):
    """生成JWT token"""
    payload = {
        'username': username,
        'exp': datetime.utcnow() + timedelta(days=7)
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)

def verify_token(token):
    """验证JWT token"""
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload['username']
    except:
        return None

def login_required(f):
    """登录验证装饰器"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        token = request.headers.get('Authorization')
        if not token:
            return jsonify({'error': '未提供token'}), 401
        
        if token.startswith('Bearer '):
            token = token[7:]
        
        username = verify_token(token)
        if not username:
            return jsonify({'error': 'token无效或已过期'}), 401
        
        request.username = username
        return f(*args, **kwargs)
    return decorated_function


def estimate_flow_value(sequence, model_type='lstm', prediction_length=6):
    """根据历史序列估计未来流量，模型异常时回退为历史均值。"""
    if not isinstance(sequence, list) or len(sequence) == 0:
        return 0.0

    try:
        seq = np.array(sequence, dtype=float)
    except Exception:
        return 0.0

    if len(seq) < 12:
        return float(np.mean(seq))

    try:
        pred = predictor.predict(seq, model_type, prediction_length)
        return float(np.mean(pred))
    except Exception:
        window = max(1, min(len(seq), prediction_length if prediction_length else 6))
        return float(np.mean(seq[-window:]))


def normalize_values(values):
    """将一组非负值归一化到[0, 1]。"""
    if not values:
        return []

    max_val = max(values)
    if max_val <= 0:
        return [0.0 for _ in values]
    return [float(v) / max_val for v in values]


def build_candidate_edges(nodes, max_edge_distance_m=None):
    """根据节点自动生成候选边（无向）。"""
    edges = []
    for node_a, node_b in combinations(nodes, 2):
        distance = haversine_distance_m(node_a, node_b)
        if max_edge_distance_m and distance > max_edge_distance_m:
            continue
        edges.append({
            'from': node_a['id'],
            'to': node_b['id'],
            'distance': distance
        })
    return edges


@app.route('/')
def index():
    """首页"""
    return send_from_directory('../static', 'index.html')

@app.route('/login')
def login_page():
    """登录页面"""
    return send_from_directory('../static', 'login.html')

@app.route('/api/auth/register', methods=['POST'])
def register():
    """用户注册接口"""
    try:
        data = request.json
        username = data.get('username', '').strip()
        email = data.get('email', '').strip()
        password = data.get('password', '')
        
        if not username or not email or not password:
            return jsonify({'error': '请填写所有字段'}), 400
        
        if len(username) < 3 or len(username) > 20:
            return jsonify({'error': '用户名长度应在3-20个字符之间'}), 400
        
        if len(password) < 6:
            return jsonify({'error': '密码长度至少6个字符'}), 400
        
        users = load_users()
        
        if username in users:
            return jsonify({'error': '用户名已存在'}), 400
        
        # 检查邮箱是否已注册
        for user in users.values():
            if user.get('email') == email:
                return jsonify({'error': '邮箱已被注册'}), 400
        
        # 创建新用户
        users[username] = {
            'username': username,
            'email': email,
            'password': hash_password(password),
            'created_at': datetime.now().isoformat()
        }
        
        save_users(users)
        
        return jsonify({
            'success': True,
            'message': '注册成功'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/auth/login', methods=['POST'])
def login():
    """用户登录接口"""
    try:
        data = request.json
        username = data.get('username', '').strip()
        password = data.get('password', '')
        
        if not username or not password:
            return jsonify({'error': '请填写用户名和密码'}), 400
        
        users = load_users()
        
        if username not in users:
            return jsonify({'error': '用户名或密码错误'}), 401
        
        user = users[username]
        
        if user['password'] != hash_password(password):
            return jsonify({'error': '用户名或密码错误'}), 401
        
        # 生成token
        token = generate_token(username)
        
        return jsonify({
            'success': True,
            'token': token,
            'username': username,
            'message': '登录成功'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/auth/logout', methods=['POST'])
def logout():
    """用户登出接口"""
    return jsonify({
        'success': True,
        'message': '登出成功'
    })

@app.route('/api/auth/check', methods=['GET'])
def check_auth():
    """检查登录状态"""
    token = request.headers.get('Authorization')
    if not token:
        return jsonify({'authenticated': False}), 401
    
    if token.startswith('Bearer '):
        token = token[7:]
    
    username = verify_token(token)
    if username:
        return jsonify({
            'authenticated': True,
            'username': username
        })
    else:
        return jsonify({'authenticated': False}), 401


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    预测接口
    请求格式: {
        "sequence": [1, 2, 3, ...],  # 历史流量序列（至少12个值）
        "model_type": "lstm",  # 模型类型: "rnn" 或 "lstm"
        "prediction_length": 6  # 预测长度（时间步数），可选，默认使用模型默认值（3）
    }
    """
    try:
        data = request.json
        sequence = data.get('sequence')
        model_type = data.get('model_type', 'lstm')
        prediction_length = data.get('prediction_length')  # 可选参数
        
        if sequence is None:
            return jsonify({'error': '缺少sequence参数'}), 400
        
        if not isinstance(sequence, list):
            return jsonify({'error': 'sequence必须是列表'}), 400
        
        if len(sequence) < 12:
            return jsonify({'error': '历史流量序列至少需要12个值'}), 400
        
        if prediction_length is not None:
            if not isinstance(prediction_length, int) or prediction_length < 1:
                return jsonify({'error': 'prediction_length必须是大于0的整数'}), 400
        
        sequence = np.array(sequence)
        
        # 预测
        prediction = predictor.predict(sequence, model_type, prediction_length)
        
        return jsonify({
            'success': True,
            'prediction': prediction.tolist(),
            'model_type': model_type,
            'prediction_length': len(prediction)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict_batch', methods=['POST'])
def predict_batch():
    """
    批量预测接口
    请求格式: {
        "sequences": [[1,2,3,...], [4,5,6,...], ...],
        "model_type": "lstm"
    }
    """
    try:
        data = request.json
        sequences = data.get('sequences')
        model_type = data.get('model_type', 'lstm')
        
        if sequences is None:
            return jsonify({'error': '缺少sequences参数'}), 400
        
        sequences = np.array(sequences)
        
        # 批量预测
        predictions = predictor.predict_batch(sequences, model_type)
        
        return jsonify({
            'success': True,
            'predictions': predictions.tolist(),
            'model_type': model_type
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/comparison', methods=['GET'])
def get_comparison():
    """获取模型对比结果"""
    try:
        comparison_path = os.path.join(model_dir, 'model_comparison.json')
        if os.path.exists(comparison_path):
            with open(comparison_path, 'r', encoding='utf-8') as f:
                comparison = json.load(f)
            return jsonify({'success': True, 'comparison': comparison})
        else:
            return jsonify({'error': '对比结果文件不存在'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/plots/<filename>')
def get_plot(filename):
    """获取可视化图表"""
    plot_dir = os.path.join(model_dir, 'plots')
    plot_path = os.path.join(plot_dir, filename)
    
    if os.path.exists(plot_path):
        return send_from_directory(plot_dir, filename)
    else:
        return jsonify({'error': '图表文件不存在'}), 404

@app.route('/api/plots/list', methods=['GET'])
def list_plots():
    """获取所有可用的图表列表"""
    try:
        plot_dir = os.path.join(model_dir, 'plots')
        if not os.path.exists(plot_dir):
            return jsonify({'success': True, 'plots': []})
        
        plots = []
        plot_files = {
            'RNN_training_curves.png': {
                'name': 'RNN训练曲线',
                'description': 'RNN模型训练损失和学习率变化曲线'
            },
            'LSTM_training_curves.png': {
                'name': 'LSTM训练曲线',
                'description': 'LSTM模型训练损失和学习率变化曲线'
            },
            'metrics_comparison.png': {
                'name': '指标对比图',
                'description': 'RNN和LSTM模型各项性能指标对比'
            },
            'prediction_comparison.png': {
                'name': '预测结果对比',
                'description': 'RNN和LSTM模型预测值与真实值对比'
            },
            'scatter_comparison.png': {
                'name': '散点对比图',
                'description': '预测值vs真实值散点图，展示模型拟合度'
            },
            'error_distribution.png': {
                'name': '误差分布图',
                'description': 'RNN和LSTM模型预测误差分布直方图'
            }
        }
        
        for filename, info in plot_files.items():
            filepath = os.path.join(plot_dir, filename)
            if os.path.exists(filepath):
                plots.append({
                    'filename': filename,
                    'name': info['name'],
                    'description': info['description'],
                    'url': f'/api/plots/{filename}'
                })
        
        return jsonify({'success': True, 'plots': plots})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    """健康检查接口"""
    return jsonify({
        'status': 'ok',
        'rnn_loaded': predictor.rnn_model is not None,
        'lstm_loaded': predictor.lstm_model is not None
    })


@app.route('/api/route/plan', methods=['POST'])
def route_plan():
    """
    路径规划接口（Dijkstra）
    请求格式:
    {
      "nodes": [{"id": "START", "lng": 116.3, "lat": 39.9, "flow_sequence": [...]}, ...],
      "start_id": "START",
      "end_id": "END",
      "edges": [{"from": "A", "to": "B", "distance": 1200, "sequence": [...], "road_path": [{"lng": 0, "lat": 0}, ...]}],  # 可选
      "model_type": "lstm",
      "prediction_length": 6,
      "distance_weight": 0.7,
      "flow_weight": 0.3,
      "max_edge_distance_m": 2000,
      "directed": false,
      "enforce_road_only": true  # true时必须传edges并携带道路几何
    }
    """
    try:
        data = request.json or {}
        nodes = data.get('nodes', [])
        start_id = data.get('start_id')
        end_id = data.get('end_id')
        model_type = data.get('model_type', 'lstm')
        prediction_length = data.get('prediction_length', 6)
        distance_weight = float(data.get('distance_weight', 0.7))
        flow_weight = float(data.get('flow_weight', 0.3))
        directed = bool(data.get('directed', False))
        max_edge_distance_m = data.get('max_edge_distance_m')
        enforce_road_only = bool(data.get('enforce_road_only', False))

        if not isinstance(nodes, list) or len(nodes) < 2:
            return jsonify({'error': 'nodes至少需要2个节点'}), 400

        if not start_id or not end_id:
            return jsonify({'error': '缺少start_id或end_id'}), 400

        if not isinstance(prediction_length, int) or prediction_length < 1:
            return jsonify({'error': 'prediction_length必须是大于0的整数'}), 400

        if distance_weight < 0 or flow_weight < 0 or (distance_weight + flow_weight) <= 0:
            return jsonify({'error': 'distance_weight和flow_weight必须为非负且总和大于0'}), 400

        try:
            if max_edge_distance_m is not None:
                max_edge_distance_m = float(max_edge_distance_m)
                if max_edge_distance_m <= 0:
                    max_edge_distance_m = None
        except Exception:
            max_edge_distance_m = None

        node_map = {}
        for node in nodes:
            if not isinstance(node, dict):
                return jsonify({'error': 'nodes中的节点格式错误'}), 400

            node_id = str(node.get('id', '')).strip()
            if not node_id:
                return jsonify({'error': '节点id不能为空'}), 400

            if 'lng' not in node or 'lat' not in node:
                return jsonify({'error': f'节点{node_id}缺少lng或lat'}), 400

            try:
                lng = float(node['lng'])
                lat = float(node['lat'])
            except Exception:
                return jsonify({'error': f'节点{node_id}坐标无效'}), 400

            node_map[node_id] = {
                'id': node_id,
                'lng': lng,
                'lat': lat,
                'flow_sequence': node.get('flow_sequence') if isinstance(node.get('flow_sequence'), list) else None,
                'flow': float(node.get('flow', 0.0)) if isinstance(node.get('flow', 0.0), (int, float)) else 0.0
            }

        if start_id not in node_map or end_id not in node_map:
            return jsonify({'error': 'start_id或end_id不在nodes中'}), 400

        input_edges = data.get('edges')
        if isinstance(input_edges, list) and len(input_edges) > 0:
            raw_edges = []
            for edge in input_edges:
                if not isinstance(edge, dict):
                    continue
                frm = str(edge.get('from', '')).strip()
                to = str(edge.get('to', '')).strip()
                if frm not in node_map or to not in node_map or frm == to:
                    continue

                edge_distance = edge.get('distance')
                if not isinstance(edge_distance, (int, float)) or edge_distance <= 0:
                    edge_distance = haversine_distance_m(node_map[frm], node_map[to])

                road_path = edge.get('road_path')
                normalized_road_path = None
                if isinstance(road_path, list) and len(road_path) > 0:
                    tmp_path = []
                    for point in road_path:
                        if not isinstance(point, dict):
                            continue
                        if 'lng' not in point or 'lat' not in point:
                            continue
                        try:
                            tmp_path.append({
                                'lng': float(point['lng']),
                                'lat': float(point['lat'])
                            })
                        except Exception:
                            continue
                    if len(tmp_path) > 1:
                        normalized_road_path = tmp_path

                raw_edges.append({
                    'from': frm,
                    'to': to,
                    'distance': float(edge_distance),
                    'sequence': edge.get('sequence') if isinstance(edge.get('sequence'), list) else None,
                    'flow': float(edge.get('flow', 0.0)) if isinstance(edge.get('flow', 0.0), (int, float)) else None,
                    'road_path': normalized_road_path,
                })
        else:
            if enforce_road_only:
                return jsonify({'error': 'enforce_road_only=true时必须提供沿道路的edges'}), 400
            raw_edges = build_candidate_edges(list(node_map.values()), max_edge_distance_m=max_edge_distance_m)
            # 若阈值过小导致无边，回退为全连接
            if len(raw_edges) == 0:
                raw_edges = build_candidate_edges(list(node_map.values()), max_edge_distance_m=None)

        if len(raw_edges) == 0:
            return jsonify({'error': '没有可用边，无法规划路径'}), 400

        node_flow_cache = {}

        def get_node_flow(node_id):
            if node_id in node_flow_cache:
                return node_flow_cache[node_id]

            node = node_map[node_id]
            if node['flow_sequence']:
                val = estimate_flow_value(node['flow_sequence'], model_type=model_type, prediction_length=prediction_length)
            else:
                val = float(node.get('flow', 0.0))

            node_flow_cache[node_id] = val
            return val

        distances = []
        flows = []
        for edge in raw_edges:
            distances.append(float(edge['distance']))

            if isinstance(edge.get('sequence'), list) and len(edge['sequence']) > 0:
                flow_val = estimate_flow_value(edge['sequence'], model_type=model_type, prediction_length=prediction_length)
            elif isinstance(edge.get('flow'), (int, float)):
                flow_val = float(edge['flow'])
            else:
                flow_val = (get_node_flow(edge['from']) + get_node_flow(edge['to'])) / 2.0

            edge['predicted_flow'] = max(0.0, float(flow_val))
            flows.append(edge['predicted_flow'])

        norm_dist = normalize_values(distances)
        norm_flow = normalize_values(flows)

        graph_edges = []
        for idx, edge in enumerate(raw_edges):
            cost = distance_weight * norm_dist[idx] + flow_weight * norm_flow[idx]
            graph_edges.append({
                'from': edge['from'],
                'to': edge['to'],
                'distance': float(edge['distance']),
                'predicted_flow': float(edge['predicted_flow']),
                'cost': float(cost),
                'road_path': edge.get('road_path')
            })

        route_result = dijkstra_shortest_path(
            node_ids=list(node_map.keys()),
            edges=graph_edges,
            start_id=start_id,
            end_id=end_id,
            directed=directed
        )

        if not route_result['found']:
            return jsonify({'error': '起点到终点不可达，请增加节点或连边'}), 400

        path_node_ids = route_result['path_node_ids']
        path_edges = route_result['path_edges']

        total_distance = float(sum(edge['distance'] for edge in path_edges))
        total_flow = float(sum(edge['predicted_flow'] for edge in path_edges))

        path_coords = []
        path_steps = list(zip(path_node_ids[:-1], path_node_ids[1:]))
        has_road_geometry = any(
            isinstance(edge.get('road_path'), list) and len(edge.get('road_path')) > 1
            for edge in path_edges
        )

        if has_road_geometry:
            for idx, edge in enumerate(path_edges):
                step_from, step_to = edge['from'], edge['to']
                if idx < len(path_steps):
                    step_from, step_to = path_steps[idx]

                road_path = edge.get('road_path')
                if isinstance(road_path, list) and len(road_path) > 1:
                    oriented_path = road_path
                    edge_from = edge.get('from')
                    edge_to = edge.get('to')

                    # 无向图下按实际步进方向校正道路几何方向，避免终点后回折。
                    if edge_from == step_to and edge_to == step_from:
                        oriented_path = list(reversed(road_path))
                    elif len(path_coords) > 0 and path_coords[-1] == road_path[-1] and path_coords[-1] != road_path[0]:
                        oriented_path = list(reversed(road_path))

                    if len(path_coords) > 0 and path_coords[-1] == oriented_path[0]:
                        path_coords.extend(oriented_path[1:])
                    else:
                        path_coords.extend(oriented_path)
                else:
                    # 道路几何缺失时回退为节点直连，避免结果为空
                    start_point = {'lng': node_map[step_from]['lng'], 'lat': node_map[step_from]['lat']}
                    end_point = {'lng': node_map[step_to]['lng'], 'lat': node_map[step_to]['lat']}
                    if len(path_coords) > 0 and path_coords[-1] == start_point:
                        path_coords.append(end_point)
                    else:
                        path_coords.append(start_point)
                        path_coords.append(end_point)
        else:
            path_coords = [
                {'lng': node_map[node_id]['lng'], 'lat': node_map[node_id]['lat']}
                for node_id in path_node_ids
            ]

        return jsonify({
            'success': True,
            'path_node_ids': path_node_ids,
            'path_coords': path_coords,
            'path_edges': path_edges,
            'total_cost': float(route_result['total_cost']),
            'total_distance_m': total_distance,
            'total_predicted_flow': total_flow,
            'edge_count': len(path_edges),
            'road_constrained': enforce_road_only
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
