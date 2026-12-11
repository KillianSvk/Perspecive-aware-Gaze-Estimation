import torch

# for i in range(torch.cuda.device_count()):
#    print(i, torch.cuda.get_device_properties(i).name)

# print(torch.cuda.current_device())

print('PyTorch:', torch.__version__); 
print('HIP available:', torch.cuda.is_available()); 
print('HIP version:', torch.version.hip); 
print('Devices:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])