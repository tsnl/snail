#if defined(__APPLE__)
#define VOLUTE_SYM(name) _##name
#else
#define VOLUTE_SYM(name) name
#endif

.text
.p2align 4

.globl VOLUTE_SYM(volute_fcontext_jump)
VOLUTE_SYM(volute_fcontext_jump):
    .cfi_startproc
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, %rax
    movq %rdi, %rsp
    movq %rsi, %rdx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    retq
    .cfi_endproc

.p2align 4
.globl VOLUTE_SYM(volute_fcontext_ontop)
VOLUTE_SYM(volute_fcontext_ontop):
    .cfi_startproc
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, %rcx
    movq %rdi, %rsp
    movq %rcx, %rdi
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    jmpq *%rdx
    .cfi_endproc

.p2align 4
.globl VOLUTE_SYM(volute_fcontext_make)
VOLUTE_SYM(volute_fcontext_make):
    .cfi_startproc
    movq %rdi, %rax
    andq $-16, %rax
    subq $72, %rax
    xorq %rcx, %rcx
    movq %rcx, 0(%rax)
    movq %rcx, 8(%rax)
    movq %rcx, 16(%rax)
    movq %rdx, 24(%rax)
    movq %rcx, 32(%rax)
    movq %rcx, 40(%rax)
    leaq volute_fcontext_trampoline(%rip), %r8
    movq %r8, 48(%rax)
    movq %rcx, 56(%rax)
    movq %rcx, 64(%rax)
    retq
    .cfi_endproc

.p2align 4
volute_fcontext_trampoline:
    .cfi_startproc
    .cfi_undefined rip
    movq %rax, %rdi
    movq %rdx, %rsi
    callq *%r12
    ud2
    .cfi_endproc

#if defined(__linux__)
.section .note.GNU-stack,"",@progbits
#endif
