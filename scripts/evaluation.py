!pip install pytorch-fid

!python -m pytorch_fid /kaggle/working/cifar_real /kaggle/working/cifar_fake_baseline --device cuda:0
!python -m pytorch_fid /kaggle/working/cifar_real /kaggle/working/cifar_fake_private --device cuda:0

!python -m pytorch_fid /kaggle/working/mnist_real /kaggle/working/mnist_fake_baseline --device cuda:0
!python -m pytorch_fid /kaggle/working/mnist_real /kaggle/working/mnist_fake_private --device cuda:0