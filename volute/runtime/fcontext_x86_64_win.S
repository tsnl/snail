.text
.p2align 4

/*
 * Windows x64 ABI (mingw-w64 / windows-gnu):
 * 16-byte struct VoluteTransfer is returned via caller-allocated hidden pointer
 * in %rcx (and passed by pointer in %rcx/%rdx for >8-byte struct args).
 *   jump(%rcx=ret, %rdx=to, %r8=vp) -> %rax (target's saved ret)
 *   ontop(%rcx=ret, %rdx=to, %r8=vp, %r9=fn)
 *   make(%rcx=sp, %rdx=size, %r8=fn) -> %rax (initial fcontext)
 *
 * Frame layout (264 bytes below return address; 264 % 16 == 8 so %rsp % 16 == 0):
 *   0..159:   xmm6..xmm15
 *   160:      gs:0x08   (NT_TIB.StackBase)
 *   168:      gs:0x10   (NT_TIB.StackLimit)
 *   176:      gs:0x1478 (TEB.DeallocationStack)
 *   184..240: r15, r14, r13, r12, rsi, rdi, rbx, rbp
 *   248:      saved hidden VoluteTransfer* return pointer (%rcx)
 *   256:      alignment padding
 *   264:      return address
 */

.globl volute_fcontext_jump
volute_fcontext_jump:
    .cfi_startproc
    subq $264, %rsp
    movaps %xmm6, 0(%rsp)
    movaps %xmm7, 16(%rsp)
    movaps %xmm8, 32(%rsp)
    movaps %xmm9, 48(%rsp)
    movaps %xmm10, 64(%rsp)
    movaps %xmm11, 80(%rsp)
    movaps %xmm12, 96(%rsp)
    movaps %xmm13, 112(%rsp)
    movaps %xmm14, 128(%rsp)
    movaps %xmm15, 144(%rsp)
    movq %gs:0x08, %r10
    movq %r10, 160(%rsp)
    movq %gs:0x10, %r10
    movq %r10, 168(%rsp)
    movq %gs:0x1478, %r10
    movq %r10, 176(%rsp)
    movq %r15, 184(%rsp)
    movq %r14, 192(%rsp)
    movq %r13, 200(%rsp)
    movq %r12, 208(%rsp)
    movq %rsi, 216(%rsp)
    movq %rdi, 224(%rsp)
    movq %rbx, 232(%rsp)
    movq %rbp, 240(%rsp)
    movq %rcx, 248(%rsp)

    movq %rsp, %rax
    movq %rdx, %rsp
    movq 248(%rsp), %rcx
    movq %rax, 0(%rcx)
    movq %r8, 8(%rcx)

    movq 160(%rsp), %r10
    movq %r10, %gs:0x08
    movq 168(%rsp), %r10
    movq %r10, %gs:0x10
    movq 176(%rsp), %r10
    movq %r10, %gs:0x1478
    movaps 0(%rsp), %xmm6
    movaps 16(%rsp), %xmm7
    movaps 32(%rsp), %xmm8
    movaps 48(%rsp), %xmm9
    movaps 64(%rsp), %xmm10
    movaps 80(%rsp), %xmm11
    movaps 96(%rsp), %xmm12
    movaps 112(%rsp), %xmm13
    movaps 128(%rsp), %xmm14
    movaps 144(%rsp), %xmm15
    movq 184(%rsp), %r15
    movq 192(%rsp), %r14
    movq 200(%rsp), %r13
    movq 208(%rsp), %r12
    movq 216(%rsp), %rsi
    movq 224(%rsp), %rdi
    movq 232(%rsp), %rbx
    movq 240(%rsp), %rbp
    addq $264, %rsp
    movq %rcx, %rax
    retq
    .cfi_endproc

.p2align 4
.globl volute_fcontext_ontop
volute_fcontext_ontop:
    .cfi_startproc
    subq $264, %rsp
    movaps %xmm6, 0(%rsp)
    movaps %xmm7, 16(%rsp)
    movaps %xmm8, 32(%rsp)
    movaps %xmm9, 48(%rsp)
    movaps %xmm10, 64(%rsp)
    movaps %xmm11, 80(%rsp)
    movaps %xmm12, 96(%rsp)
    movaps %xmm13, 112(%rsp)
    movaps %xmm14, 128(%rsp)
    movaps %xmm15, 144(%rsp)
    movq %gs:0x08, %r10
    movq %r10, 160(%rsp)
    movq %gs:0x10, %r10
    movq %r10, 168(%rsp)
    movq %gs:0x1478, %r10
    movq %r10, 176(%rsp)
    movq %r15, 184(%rsp)
    movq %r14, 192(%rsp)
    movq %r13, 200(%rsp)
    movq %r12, 208(%rsp)
    movq %rsi, 216(%rsp)
    movq %rdi, 224(%rsp)
    movq %rbx, 232(%rsp)
    movq %rbp, 240(%rsp)
    movq %rcx, 248(%rsp)

    movq %rsp, %rax
    movq %rdx, %rsp
    movq 248(%rsp), %rcx
    movq %rax, 0(%rcx)
    movq %r8, 8(%rcx)

    movq 160(%rsp), %r10
    movq %r10, %gs:0x08
    movq 168(%rsp), %r10
    movq %r10, %gs:0x10
    movq 176(%rsp), %r10
    movq %r10, %gs:0x1478
    movaps 0(%rsp), %xmm6
    movaps 16(%rsp), %xmm7
    movaps 32(%rsp), %xmm8
    movaps 48(%rsp), %xmm9
    movaps 64(%rsp), %xmm10
    movaps 80(%rsp), %xmm11
    movaps 96(%rsp), %xmm12
    movaps 112(%rsp), %xmm13
    movaps 128(%rsp), %xmm14
    movaps 144(%rsp), %xmm15
    movq 184(%rsp), %r15
    movq 192(%rsp), %r14
    movq 200(%rsp), %r13
    movq 208(%rsp), %r12
    movq 216(%rsp), %rsi
    movq 224(%rsp), %rdi
    movq 232(%rsp), %rbx
    movq 240(%rsp), %rbp
    addq $264, %rsp
    jmpq *%r9
    .cfi_endproc

.p2align 4
.globl volute_fcontext_make
volute_fcontext_make:
    .cfi_startproc
    movq %rcx, %rax
    andq $-16, %rax
    movq %rax, %r9
    movq %rax, %r10
    subq %rdx, %r10
    leaq -16(%rax), %r11
    subq $288, %rax

    xorq %rcx, %rcx
    movq $36, %rdx
1:
    decq %rdx
    movq %rcx, (%rax,%rdx,8)
    jnz 1b

    movq %r9, 160(%rax)
    movq %r10, 168(%rax)
    movq %r10, 176(%rax)
    movq %r8, 208(%rax)
    movq %r11, 248(%rax)
    leaq volute_fcontext_trampoline(%rip), %r11
    movq %r11, 264(%rax)
    retq
    .cfi_endproc

.p2align 4
volute_fcontext_trampoline:
    .cfi_startproc
    .cfi_undefined rip
    subq $32, %rsp
    movq %rax, %rcx
    callq *%r12
    ud2
    .cfi_endproc
