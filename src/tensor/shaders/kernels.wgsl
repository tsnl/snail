// Immediate-mode Float32 tensor compute kernels for wgpu-native.
//
// Binding convention shared across entry points (auto-derived per pipeline):
//   @binding(0): params  (read-only i32 parameter buffer)
//   @binding(1): in_a    (read-only f32 input tensor A)
//   @binding(2): in_b    (read-only f32 input tensor B)
//   @binding(3): out_buf (read-write f32 output tensor)

@group(0) @binding(0) var<storage, read> params: array<i32>;
@group(0) @binding(1) var<storage, read> in_a: array<f32>;
@group(0) @binding(2) var<storage, read> in_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

fn flat_offset(flat: u32, rank: i32, base_offset: i32, shape_base: i32, stride_base: i32) -> i32 {
    var rem = i32(flat);
    var pos = base_offset;
    for (var i = rank - 1; i >= 0; i = i - 1) {
        let dim = params[shape_base + i];
        let coord = rem % dim;
        rem = rem / dim;
        pos = pos + coord * params[stride_base + i];
    }
    return pos;
}

// params: [n, value_bits]
@compute @workgroup_size(64)
fn fill_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = u32(params[0]);
    if (gid.x >= n) {
        return;
    }
    out_buf[gid.x] = bitcast<f32>(params[1]);
}

// params: [n, op, rank, offset, shape[0..7], strides[0..7]]
// op: 0=copy, 1=neg, 2=exp, 3=log, 4=sqrt, 5=tanh, 6=relu
@compute @workgroup_size(64)
fn unary_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = u32(params[0]);
    if (gid.x >= n) {
        return;
    }
    let op = params[1];
    let rank = params[2];
    let offset = params[3];
    let idx = flat_offset(gid.x, rank, offset, 4, 12);
    let x = in_a[idx];
    var y = x;
    if (op == 1) {
        y = -x;
    } else if (op == 2) {
        y = exp(x);
    } else if (op == 3) {
        y = log(x);
    } else if (op == 4) {
        y = sqrt(x);
    } else if (op == 5) {
        y = tanh(x);
    } else if (op == 6) {
        y = max(x, 0.0);
    }
    out_buf[gid.x] = y;
}

// params: [n, op, rank, off_a, off_b, shape[0..7], sa[0..7], sb[0..7]]
// op: 0=add, 1=sub, 2=mul, 3=div, 4=gt_mask, 5=eq_mask
@compute @workgroup_size(64)
fn binary_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = u32(params[0]);
    if (gid.x >= n) {
        return;
    }
    let op = params[1];
    let rank = params[2];
    let ia = flat_offset(gid.x, rank, params[3], 5, 13);
    let ib = flat_offset(gid.x, rank, params[4], 5, 21);
    let a = in_a[ia];
    let b = in_b[ib];
    var y = 0.0;
    if (op == 0) {
        y = a + b;
    } else if (op == 1) {
        y = a - b;
    } else if (op == 2) {
        y = a * b;
    } else if (op == 3) {
        y = a / b;
    } else if (op == 4) {
        y = select(0.0, 1.0, a > b);
    } else if (op == 5) {
        y = select(0.0, 1.0, a == b);
    }
    out_buf[gid.x] = y;
}

// params: [n, op, rank, off_a, scalar_bits, shape[0..7], sa[0..7]]
// op: 0=add, 1=sub, 2=mul, 3=div
@compute @workgroup_size(64)
fn binary_scalar_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = u32(params[0]);
    if (gid.x >= n) {
        return;
    }
    let op = params[1];
    let rank = params[2];
    let ia = flat_offset(gid.x, rank, params[3], 5, 13);
    let a = in_a[ia];
    let s = bitcast<f32>(params[4]);
    var y = 0.0;
    if (op == 0) {
        y = a + s;
    } else if (op == 1) {
        y = a - s;
    } else if (op == 2) {
        y = a * s;
    } else if (op == 3) {
        y = a / s;
    }
    out_buf[gid.x] = y;
}

// params: [out_n, op, rank, offset, axis_len, axis_stride, out_shape[0..7], strides[0..7]]
// op: 0=sum, 1=max
@compute @workgroup_size(64)
fn reduce_axis_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_n = u32(params[0]);
    if (gid.x >= out_n) {
        return;
    }
    let op = params[1];
    let rank = params[2];
    let offset = params[3];
    let axis_len = params[4];
    let axis_stride = params[5];
    let base = flat_offset(gid.x, rank, offset, 6, 14);
    var acc = 0.0;
    var start_k = 0;
    if (op == 1) {
        acc = in_a[base];
        start_k = 1;
    }
    for (var k = start_k; k < axis_len; k = k + 1) {
        let v = in_a[base + k * axis_stride];
        if (op == 0) {
            acc = acc + v;
        } else {
            acc = max(acc, v);
        }
    }
    out_buf[gid.x] = acc;
}

// params: [n, rank, offset, shape[0..7], strides[0..7]]
var<workgroup> wg_sum: array<f32, 256>;

@compute @workgroup_size(256)
fn sum_all_kernel(@builtin(local_invocation_id) lid: vec3<u32>) {
    let n = u32(params[0]);
    let rank = params[1];
    let offset = params[2];
    var acc = 0.0;
    var i = lid.x;
    while (i < n) {
        let idx = flat_offset(i, rank, offset, 3, 11);
        acc = acc + in_a[idx];
        i = i + 256u;
    }
    wg_sum[lid.x] = acc;
    workgroupBarrier();
    var stride = 128u;
    while (stride > 0u) {
        if (lid.x < stride) {
            wg_sum[lid.x] = wg_sum[lid.x] + wg_sum[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lid.x == 0u) {
        out_buf[0] = wg_sum[0];
    }
}

// params: [batch_n, m, k_len, n, off_a, off_b, sa_m, sa_k, sb_k, sb_n,
//          batch_rank, batch_shape[0..5], sa_batch[0..5], sb_batch[0..5]]
@compute @workgroup_size(16, 16, 1)
fn matmul_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let batch_n = u32(params[0]);
    let m = u32(params[1]);
    let k_len = params[2];
    let n = u32(params[3]);
    let col = gid.x;
    let row = gid.y;
    let batch = gid.z;
    if (col >= n || row >= m || batch >= batch_n) {
        return;
    }
    let off_a = params[4];
    let off_b = params[5];
    let sa_m = params[6];
    let sa_k = params[7];
    let sb_k = params[8];
    let sb_n = params[9];
    let batch_rank = params[10];
    let base_a = flat_offset(batch, batch_rank, off_a, 11, 17);
    let base_b = flat_offset(batch, batch_rank, off_b, 11, 23);
    var acc = 0.0;
    for (var k = 0; k < k_len; k = k + 1) {
        let va = in_a[base_a + i32(row) * sa_m + k * sa_k];
        let vb = in_b[base_b + k * sb_k + i32(col) * sb_n];
        acc = acc + va * vb;
    }
    out_buf[batch * m * n + row * n + col] = acc;
}
