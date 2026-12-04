# Created by hanjunyi
# Copied compiler source; original authorship retained.
from ...adr.base import Op, Tensor, Tuple
from ...utils import tools
from dlavm import ne
from dlavm.device import ohbm_accel

'''
OHBM (On-Chip HBM Accelerator) Reshape Operation
===============================================

功能说明：
--------
Reshape操作用于改变张量的形状，但不改变数据。

支持的reshape模式：
1. 静态形状：所有维度都是已知常量
2. 半动态形状：部分维度是动态的（如token变量），使用-1表示需要推断的维度

示例：
--------
输入形状：[1, token, 256]  (token是动态变量)
新形状：  [2, -1, 128]    (使用-1表示自动推断)
输出形状：[2, token, 128]

@brief: Reshape op
  @args[0]: input feature data, [x] - 输入特征数据
  @attrs: new_shape - 新的形状
  @output: Tensor, [x] - 输出张量
'''
@Op.RegisterAttrs("reshape", "rel", ohbm_accel.OHBM)
def ReshapeRel(args, attrs):
    # 参数检查：reshape只接受一个输入张量
    if len(args) not in [1]:
        return False, "error length arguments! support 1, found " + str(len(args))
    
    # 获取参数
    new_shape = attrs["new_shape"]      # 新形状，例如：[16, -1, 128]
    device = args[0].device            # 设备类型
    dtype = args[0].dtype              # 数据类型
    dshape = args[0].shape            # 输入形状，例如：[1, token, 2048]
    
    '''
    cumprod_with_dynamic函数
    ====================
    功能：计算形状的乘积，同时分离动态维度和静态维度
    
    返回值：[dynamic_prod, static_prod]
      - dynamic_prod: 动态维度的乘积（如果是-1则返回-1）
      - static_prod: 静态常量维度的乘积
      
    示例：
      输入：[1, token, 2048]
      - 1是静态常数：static_prod = 1 * 1 = 1
      - token是动态变量（ne.Expr类型）：dynamic_prod = token
      - 2048是静态常数：static_prod = 1 * 2048 = 2048
      返回：[token, 2048]
      
    输入：[16, -1, 128]
      - 16是静态常数：static_prod = 1 * 16 = 16
      - -1是特殊标记：dynamic_prod = -1
      - 128是静态常数：static_prod = 16 * 128 = 2048
      返回：[-1, 2048]
    '''
    def cumprod_with_dynamic(shape):
        split_shape = [1, 1]  # [dynamic_prod, static_prod]
        for n in shape:
            if isinstance(n, ne.Expr):
                # n是动态变量（如token）
                split_shape[0] = split_shape[0] * n
            elif n == -1:
                # -1表示需要推断的维度
                split_shape[0] = -1
            else:
                # n是静态常量（如16, 128, 2048等）
                split_shape[1] = split_shape[1] * n
        return split_shape
    
    # 计算输入形状和新形状的乘积分离
    d_size = cumprod_with_dynamic(dshape)  # 例如：[token, 2048]
    n_size = cumprod_with_dynamic(new_shape)  # 例如：[-1, 2048]
    
    '''
    情况1：输入形状全是静态常量（没有动态变量）
    =========================================
    例如：输入 [4, 256, 128] -> d_size = [1, 4*256*128]
    '''
    if isinstance(d_size[0], int) and d_size[0] == 1:
        if n_size[0] == -1:
            # 新形状包含-1，需要推断
            # 检查：总元素数必须能被已知维度整除
            if d_size[1] % n_size[1]:
                return False, "could not find a integer for -1 new shape"
            # 推断-1对应的值
            d_size[0] = d_size[1] // n_size[1]
            # 构建输出形状，替换-1为推断值
            oshape = [i if i != -1 else d_size[0] for i in new_shape]
        else:
            # 新形状没有-1，检查静态形状是否匹配
            if d_size[1] != n_size[1]:
                return False, "new_shape does not match origin shape"
            oshape = new_shape
    else:
        '''
        情况2：输入形状包含动态变量（如token）
        ==========================================
        例如：输入 [1, token, 2048] -> d_size = [token, 2048]
        
        关键检查：静态维度必须匹配！
        ------------------------------
        这里就是vision_only.py报错的地方！
        
        场景：
        - 输入：[1, token, 2048]  -> d_size = [token, 2048]
        - 新形状：[16, -1, 128]     -> n_size = [-1, 2048]
        
        检查：d_size[1] (2048) == n_size[1] (2048) ✓ 通过
        
        如果静态维度不匹配，就会报错：
        "does not support dynamic case which static shape does not match"
        
        例如：
        - 输入：[1, token, 2048]  -> d_size = [token, 2048]
        - 新形状：[8, -1, 256]      -> n_size = [-1, 2048]  ✓
        - 新形状：[16, -1, 128]     -> n_size = [-1, 2048]  ✓
        - 新形状：[12, -1, 180]     -> n_size = [-1, 2160]  ✗ 错误！
        '''
        if d_size[1] != n_size[1]:
            return False, "does not support dynamic case which static shape does not match"
        
        '''
        动态形状必须使用-1支持
        ---------------------
        这个检查确保：当输入有动态变量时，新形状必须包含-1来推断动态维度
        
        错误示例：
        - 输入：[1, token, 2048] (动态)
        - 新形状：[16, token, 128] (错误！没有-1)
        
        正确示例：
        - 输入：[1, token, 2048] (动态)
        - 新形状：[16, -1, 128] (正确！使用-1)
        '''
        if not (isinstance(d_size[0], ne.Expr) and n_size[0] == -1):
            return False, "dynamic shape should use -1 support"
        
        '''
        构建输出形状
        -------------
        将new_shape中的-1替换为动态表达式
        例如：
        - new_shape: [16, -1, 128]
        - d_size[0]: token (动态变量)
        - 输出：[16, token, 128]
        
        注意：d_size[0].simplify()会简化动态表达式
        '''
        oshape = [i if i != -1 else d_size[0].simplify() for i in new_shape]
    
    # 返回成功和输出张量
    return True, Tensor(oshape, dtype, device)


'''
错误原因分析（vision_only.py的情况）
================================

在vision_only.py中，代码执行路径：

1. Patch Embed输出：[1, token, 1536] 或 [1, token, 1024]
   - 这是动态形状，包含token变量

2. Q/K/V投影后：[1, token, 2048]
   - 静态维度乘积：1 * 2048 = 2048

3. Reshape: [1, token, 2048] -> [16, -1, 128]
   - 输入：d_size = [token, 2048]
   - 新形状：n_size = [-1, 2048]
   
4. 检查：d_size[1] (2048) == n_size[1] (16*128=2048) ✓
   
5. 但是，为什么会报错？
   
可能的原因：
-----------
A. 中间某个操作改变了静态维度乘积
   - 如果某个MVM的输出维度不是2048，就会导致不匹配
   
B. 类型推断问题
   - dshape可能是[1, token, <某个错误的值>]
   
C. MVM的权重形状不匹配
   - q_wt: [2048, 1536] 应该产生 [1, token, 2048]
   - 但如果权重文件实际是其他维度，就会导致问题

调试建议：
--------
1. 在每个reshape前打印输入和输出形状
2. 检查所有MVM的权重形状是否正确
3. 验证HBM数据文件的实际维度
'''