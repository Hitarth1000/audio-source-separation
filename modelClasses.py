#Class declirations
import torch
import torch.nn as nn

#This is the class for our generator
class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1):
        super().__init__()
        #nn.Sequential runs these in a sequence
        #nn.Conv2d takes input channels, output channels, kernal size and padding around the image
        #nn.nn.BatchNorm2d takes # channels and normailzes them (takes each (cell - mean of channel) / std of channel), this keeps the numbers close to 0 for stabel learning
        #nn.ReLU takes tensor and then makes all the negatives to 0 so our model picks up on complex patterns
        #nn.MaxPool2d takes a number and keeps only the largest number, this is how we shrink tensor rows and columns
        #nn.ConvTranspose2d is exact opposite of nn.Conv2d. Stride parameter helps us make output channels by determing how much we want to jump by to make the next window
        #nn.Sigmoid squaches all the numbers [0,1] for how much of the orignal bin to keep
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
        self.enc3 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
        self.pool = nn.MaxPool2d(2) # splits each channel into 2x2 blocks
        self.dec3 = nn.Sequential(nn.ConvTranspose2d(64, 32, 2, stride=2), nn.BatchNorm2d(32), nn.ReLU()) # stide determines how far the output of adjecent blocks need to be placed
        self.dec2 = nn.Sequential(nn.ConvTranspose2d(64, 16, 2, stride=2), nn.BatchNorm2d(16), nn.ReLU())
        self.out = nn.Sequential(nn.Conv2d(32, out_ch, 3, padding=1), nn.Sigmoid())

    def forward(self, x): # runs this when object is called automaticly
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d3 = self.dec3(e3)
        d3 = torch.cat([d3, e2], dim=1)
        d2 = self.dec2(d3)
        d2 = torch.cat([d2, e1], dim=1)
        return self.out(d2)

#Class for the discriminator
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        #nn.LeakyReLU is like a ReLU but we simply multiple all the negatives by the input to the function
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 1, 4, stride=1, padding=1),
        )
    def forward(self, x):
        return self.net(x)